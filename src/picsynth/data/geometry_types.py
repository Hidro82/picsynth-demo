"""Internal geometry records used by the compiler; users author design.yaml and dataset.yaml."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CANONICAL_CHANNELS = frozenset(
    {
        "structure",
        "grating",
        "metal",
        "text",
        "lithography_marker",
        "dummy_fill",
        "oxide_opening",
    }
)


@dataclass(frozen=True)
class LayerRule:
    key: str
    name: str
    channels: tuple[str, ...]
    geometry_role: str
    operation: str = "add"
    ignore: bool = False
    source_cell: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def layer_tuple(self) -> tuple[int, int]:
        layer, datatype = self.key.split("/")
        return (int(layer), int(datatype))


@dataclass(frozen=True)
class DesignRegion:
    name: str
    bbox_um: tuple[float, float, float, float]


@dataclass(frozen=True)
class StructureExtractionConfig:
    stitch_eps_um: float
    roles: dict[str, str]
    min_core_size_um: float = 0.0


@dataclass(frozen=True)
class DesignContract:
    path: Path
    design_id: str
    source_path: Path
    source_format: str
    top_cell: str
    units: str
    layer_rules: dict[str, LayerRule]
    cell_layer_rules: tuple[LayerRule, ...]
    regions: dict[str, DesignRegion]
    ignored_cells: frozenset[str]
    instance_families: dict[str, Any]
    unmapped_layer_policy: str
    raw: dict[str, Any]
    structure_extraction: StructureExtractionConfig | None = None

    def rule_for(self, source_cell: str, layer: int, datatype: int) -> LayerRule | None:
        key = f"{layer}/{datatype}"
        for rule in self.cell_layer_rules:
            if rule.source_cell == source_cell and rule.key == key:
                return rule
        return self.layer_rules.get(key)


@dataclass(frozen=True)
class Orientation:
    rotate_deg: int = 0
    flip_x: bool = False
    flip_y: bool = False


@dataclass(frozen=True)
class PhysicalExtent:
    status: str
    model: str
    points_um: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class AcquisitionContract:
    path: Path
    acquisition_id: str
    design_id: str
    role: str
    photos_path: Path
    route_path: Path | None
    resolution_px: tuple[int, int]
    fov_um: tuple[float, float] | None
    disabled_layers: frozenset[str]
    disabled_channels: frozenset[str]
    design_region: str | None
    physical_extent: PhysicalExtent | None
    orientation: Orientation
    registration_status: str
    raw: dict[str, Any]
