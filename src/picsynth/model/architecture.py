"""SPADE-style generator, style conditioning, input ablations and optional discriminators."""

from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from picsynth.model.features import GRATING_CHANNEL_NAMES
from picsynth.model.input_modes import CONTEXT_ABLATIONS, LAYOUT_INPUT_MODES

SEMANTIC_LAYOUT_CHANNELS = (
    "dummy_fill",
    "grating",
    "lithography_marker",
    "metal",
    "oxide_opening",
    "structure",
    "structure_outline",
    "text",
)


class LayoutInputAdapter(nn.Module):
    """Remove unavailable information before *every* spatial conditioning path.

    Keep tensor width/parameter count fixed for a controlled input ablation.
    The adapter has no parameters and consumes no RNG state.
    """

    def __init__(self, channels: int, mode: str = "full", channel_names=None) -> None:
        super().__init__()
        if mode not in LAYOUT_INPUT_MODES:
            raise ValueError(f"Unknown layout input mode: {mode}")
        self.mode = mode
        self.channels = int(channels)
        self.channel_names = tuple(channel_names or ())
        if self.channel_names and (
            len(self.channel_names) != channels
            or len(set(self.channel_names)) != channels
        ):
            raise ValueError("Layout channel names must be unique and match tensor width")
        self.semantic_indices = ()
        if mode != "full":
            missing = set(SEMANTIC_LAYOUT_CHANNELS) - set(self.channel_names)
            if missing:
                raise ValueError(f"Input ablation requires named semantic channels: {sorted(missing)}")
            self.semantic_indices = tuple(
                self.channel_names.index(name) for name in SEMANTIC_LAYOUT_CHANNELS
            )
        self.kept_indices = self.semantic_indices
        if mode in ("semantic_grating", "full_no_grating", *CONTEXT_ABLATIONS):
            missing = set(GRATING_CHANNEL_NAMES) - set(self.channel_names)
            if missing:
                raise ValueError(f"Grating ablation requires named descriptor channels: {sorted(missing)}")
            keep = (set(SEMANTIC_LAYOUT_CHANNELS) | set(GRATING_CHANNEL_NAMES)
                    if mode == "semantic_grating" else set(self.channel_names) - set(GRATING_CHANNEL_NAMES))
            if mode in CONTEXT_ABLATIONS:
                removed = set(CONTEXT_ABLATIONS[mode])
                if missing := removed - set(self.channel_names):
                    raise ValueError(f"Context ablation requires named channels: {sorted(missing)}")
                keep -= removed
            self.kept_indices = tuple(i for i, name in enumerate(self.channel_names) if name in keep)

    @property
    def preview_channel_names(self) -> tuple[str, ...]:
        if self.mode in ("binary", "union"):
            return (f"{self.mode}_geometry",) + tuple(f"unused_{i}" for i in range(1, self.channels))
        return self.channel_names

    def forward(self, layout: torch.Tensor) -> torch.Tensor:
        if layout.ndim != 4 or layout.shape[1] != self.channels:
            raise ValueError(f"Expected BCHW layout with {self.channels} channels")
        if self.mode == "full":
            return layout
        projected = torch.zeros_like(layout)
        if self.mode == "binary":
            # Strict union of the eight base masks; no edges, die mask or coordinates.
            projected[:, 0] = (layout[:, self.semantic_indices] > 0).any(dim=1).to(layout.dtype)
        elif self.mode == "union":
            # Preserve fractional coverage: union versus semantic changes class identity only.
            projected[:, 0] = layout[:, self.semantic_indices].amax(dim=1)
        else:
            projected[:, self.kept_indices] = layout[:, self.kept_indices]
        return projected


def generator_from_config(config: dict) -> "LayoutGenerator":
    values = dict(config)
    values["style_config"] = StyleConfig(**values["style_config"])
    return LayoutGenerator(**values)


def validate_generator_transfer(source: dict, target: dict) -> None:
    source, target = (dict(source), dict(target))
    for config in (source, target):
        config.setdefault("layout_input_mode", "full")
        config.setdefault("spade_layout_mode", "input")
        config.setdefault("layout_channel_names", None)
        if config["layout_channel_names"] is not None:
            config["layout_channel_names"] = tuple(config["layout_channel_names"])
    if source != target:
        raise ValueError(
            "--init-generator model/input configuration differs; use this variant's own Stage A"
        )


def channel_norm(channels: int) -> nn.Module:
    groups = min(16, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


@dataclass(frozen=True)
class StyleConfig:
    camera_count: int = 1
    illumination_count: int = 1
    color_count: int = 1
    numeric_features: int = 3
    embedding_dim: int = 16
    appearance_dim: int = 8
    style_dim: int = 64


class StyleConditioner(nn.Module):
    """Embed acquisition labels and combine numeric values, validity flags and appearance noise."""

    def __init__(self, config: StyleConfig) -> None:
        super().__init__()
        self.config = config
        self.camera = nn.Embedding(config.camera_count, config.embedding_dim)
        self.illumination = nn.Embedding(
            config.illumination_count, config.embedding_dim
        )
        self.color = nn.Embedding(config.color_count, config.embedding_dim)
        input_dim = (
            config.embedding_dim * 3
            + config.numeric_features * 2
            + config.appearance_dim
        )
        self.network = nn.Sequential(
            nn.Linear(input_dim, config.style_dim),
            nn.SiLU(inplace=True),
            nn.Linear(config.style_dim, config.style_dim),
        )

    def forward(
        self,
        camera_id: torch.Tensor,
        illumination_id: torch.Tensor,
        color_id: torch.Tensor,
        numeric: torch.Tensor,
        numeric_valid: torch.Tensor,
        appearance: torch.Tensor,
    ) -> torch.Tensor:
        expected = self.config.numeric_features
        if numeric.shape[-1] != expected or numeric_valid.shape[-1] != expected:
            raise ValueError(f"Expected {expected} numeric style features")
        if appearance.shape[-1] != self.config.appearance_dim:
            raise ValueError(
                f"Expected appearance code width {self.config.appearance_dim}"
            )
        values = numeric * numeric_valid
        combined = torch.cat(
            (
                self.camera(camera_id),
                self.illumination(illumination_id),
                self.color(color_id),
                values,
                numeric_valid,
                appearance,
            ),
            dim=1,
        )
        return self.network(combined)


class SpadeNorm(nn.Module):
    """Spatially modulate normalized features using resized layout and optional broadcast style."""

    def __init__(
        self,
        channels: int,
        layout_channels: int,
        style_dim: int = 0,
        hidden: int = 64,
        resample_mode: str = "nearest",
    ) -> None:
        super().__init__()
        if resample_mode not in ("nearest", "area"):
            raise ValueError(f"Unsupported resample_mode: {resample_mode}")
        self.style_dim = int(style_dim)
        self.resample_mode = resample_mode
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        self.shared = nn.Sequential(
            nn.Conv2d(layout_channels + self.style_dim, hidden, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Conv2d(hidden, channels, 3, padding=1)
        self.beta = nn.Conv2d(hidden, channels, 3, padding=1)

    def forward(
        self,
        features: torch.Tensor,
        layout: torch.Tensor,
        style: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layout = F.interpolate(
            layout, size=features.shape[-2:], mode=self.resample_mode
        )
        if self.style_dim:
            if style is None:
                raise ValueError("SpadeNorm requires a style vector when style_dim > 0")
            style_planes = style[:, :, None, None].expand(-1, -1, *layout.shape[-2:])
            conditioning = torch.cat((layout, style_planes), dim=1)
        else:
            conditioning = layout
        hidden = self.shared(conditioning)
        return self.norm(features) * (1.0 + self.gamma(hidden)) + self.beta(hidden)


class SpadeResBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layout_channels: int,
        style_dim: int,
        spade_style_dim: int = 0,
        resample_mode: str = "nearest",
    ) -> None:
        super().__init__()
        hidden = min(in_channels, out_channels)
        self.norm0 = SpadeNorm(
            in_channels,
            layout_channels,
            style_dim=spade_style_dim,
            resample_mode=resample_mode,
        )
        self.conv0 = nn.Conv2d(in_channels, hidden, 3, padding=1)
        self.norm1 = SpadeNorm(
            hidden,
            layout_channels,
            style_dim=spade_style_dim,
            resample_mode=resample_mode,
        )
        self.conv1 = nn.Conv2d(hidden, out_channels, 3, padding=1)
        self.style0 = nn.Linear(style_dim, in_channels * 2)
        self.style1 = nn.Linear(style_dim, hidden * 2)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    @staticmethod
    def modulate(features: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
        gamma, beta = affine.chunk(2, dim=1)
        return features * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]

    def forward(
        self, features: torch.Tensor, layout: torch.Tensor, style: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.norm0(features, layout, style)
        hidden = self.modulate(hidden, self.style0(style))
        hidden = self.conv0(F.silu(hidden))
        hidden = self.norm1(hidden, layout, style)
        hidden = self.modulate(hidden, self.style1(style))
        hidden = self.conv1(F.silu(hidden))
        return self.skip(features) + hidden


class LayoutGenerator(nn.Module):
    """Generate RGB crops from named layout channels and acquisition/style conditioning."""

    def __init__(
        self,
        layout_channels: int,
        base_channels: int = 32,
        style_config: StyleConfig | None = None,
        layout_resample_mode: str = "area",
        condition_spade_on_style: bool = True,
        layout_input_mode: str = "full",
        layout_channel_names: tuple[str, ...] | None = None,
        spade_layout_mode: str = "input",
    ) -> None:
        super().__init__()
        if layout_resample_mode not in ("nearest", "area"):
            raise ValueError(
                f"Unsupported layout_resample_mode: {layout_resample_mode}"
            )
        if spade_layout_mode not in ("input", "union"):
            raise ValueError(f"Unsupported spade_layout_mode: {spade_layout_mode}")
        if layout_input_mode in ("semantic_grating", "full_no_grating", *CONTEXT_ABLATIONS) and spade_layout_mode != "input":
            raise ValueError("Channel ablation requires identical input conditioning in every SPADE path")
        self.spade_layout_mode = spade_layout_mode
        self.spade_layout_input = (
            LayoutInputAdapter(layout_channels, "union", layout_channel_names)
            if spade_layout_mode == "union"
            else None
        )
        self.layout_channels = int(layout_channels)
        self.layout_input = LayoutInputAdapter(
            layout_channels, layout_input_mode, layout_channel_names
        )
        self.base_channels = int(base_channels)
        self.style_config = style_config or StyleConfig()
        self.layout_resample_mode = layout_resample_mode
        self.condition_spade_on_style = bool(condition_spade_on_style)
        self.style = StyleConditioner(self.style_config)
        spade_style_dim = (
            self.style_config.style_dim if self.condition_spade_on_style else 0
        )
        channels = base_channels * 8
        self.input = nn.Conv2d(layout_channels, channels, 3, padding=1)
        block_channels = (
            (channels, channels),
            (channels, base_channels * 4),
            (base_channels * 4, base_channels * 2),
            (base_channels * 2, base_channels),
            (base_channels, base_channels),
        )
        self.blocks = nn.ModuleList(
            [
                SpadeResBlock(
                    in_channels,
                    out_channels,
                    layout_channels,
                    self.style_config.style_dim,
                    spade_style_dim=spade_style_dim,
                    resample_mode=layout_resample_mode,
                )
                for in_channels, out_channels in block_channels
            ]
        )
        self.output_norm = SpadeNorm(
            base_channels,
            layout_channels,
            style_dim=spade_style_dim,
            resample_mode=layout_resample_mode,
        )
        self.output = nn.Conv2d(base_channels, 3, 3, padding=1)

    def forward(
        self,
        layout: torch.Tensor,
        camera_id: torch.Tensor,
        illumination_id: torch.Tensor,
        color_id: torch.Tensor,
        numeric: torch.Tensor,
        numeric_valid: torch.Tensor,
        appearance: torch.Tensor,
    ) -> torch.Tensor:
        if layout.shape[1] != self.layout_channels:
            raise ValueError(
                f"Expected {self.layout_channels} layout channels, got {layout.shape[1]}"
            )
        conditioning = (
            self.spade_layout_input(layout)
            if self.spade_layout_input is not None
            else None
        )
        layout = self.layout_input(layout)
        if conditioning is None:
            conditioning = layout
        style = self.style(
            camera_id, illumination_id, color_id, numeric, numeric_valid, appearance
        )
        initial_size = tuple((max(1, value // 16) for value in layout.shape[-2:]))
        hidden = self.input(
            F.interpolate(layout, size=initial_size, mode=self.layout_resample_mode)
        )
        for index, block in enumerate(self.blocks):
            hidden = block(hidden, conditioning, style)
            if index < len(self.blocks) - 1:
                target = tuple(
                    (
                        min(source, current * 2)
                        for source, current in zip(
                            layout.shape[-2:], hidden.shape[-2:], strict=True
                        )
                    )
                )
                hidden = F.interpolate(
                    hidden, size=target, mode="bilinear", align_corners=False
                )
        hidden = F.silu(self.output_norm(hidden, conditioning, style))
        return torch.tanh(self.output(hidden))


class PhotoPatchDiscriminator(nn.Module):
    def __init__(self, base_channels: int = 32, layers: int = 4) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 3
        for index in range(layers):
            out_channels = min(base_channels * 2**index, base_channels * 8)
            modules: list[nn.Module] = [
                nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)
            ]
            if index:
                modules.append(channel_norm(out_channels))
            modules.append(nn.LeakyReLU(0.2, inplace=True))
            blocks.append(nn.Sequential(*modules))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.logits = nn.Conv2d(in_channels, 1, 3, padding=1)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        hidden = image
        for block in self.blocks:
            hidden = block(hidden)
            features.append(hidden)
        features.append(self.logits(hidden))
        return features


class MultiScalePhotoDiscriminator(nn.Module):
    def __init__(
        self, base_channels: int = 32, scales: int = 3, layers: int = 4
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            (PhotoPatchDiscriminator(base_channels, layers) for _ in range(scales))
        )

    def forward(self, image: torch.Tensor) -> list[list[torch.Tensor]]:
        outputs: list[list[torch.Tensor]] = []
        current = image
        for index, discriminator in enumerate(self.discriminators):
            outputs.append(discriminator(current))
            if index < len(self.discriminators) - 1:
                current = F.avg_pool2d(
                    current, kernel_size=3, stride=2, padding=1, count_include_pad=False
                )
        return outputs


def initialize_renderer_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, 0.0, 0.02)
