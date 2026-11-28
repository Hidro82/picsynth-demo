"""Read GDS/OAS, resolve layer rules and instance transforms; no image registration fitting."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Mapping
import cv2
import gdstk
import numpy as np
from picsynth.data.geometry_types import (
    AcquisitionContract,
    CANONICAL_CHANNELS,
    DesignContract,
    LayerRule,
    Orientation,
)
from picsynth.model.tensor import binary_edge

OCCUPANCY_ORDER = (
    "structure",
    "grating",
    "metal",
    "text",
    "lithography_marker",
    "dummy_fill",
    "oxide_opening",
)
EDGE_SOURCES = ("structure", "grating", "metal")


@dataclass(frozen=True)
class CompiledPolygon:
    source_cell: str
    layer: int
    datatype: int
    points_um: np.ndarray
    repetition_offsets_um: np.ndarray
    bbox_um: tuple[float, float, float, float]
    rule: LayerRule

    @property
    def layer_key(self) -> str:
        return f"{self.layer}/{self.datatype}"


@dataclass(frozen=True)
class CompiledDesign:
    contract: DesignContract
    polygons: tuple[CompiledPolygon, ...]
    bbox_um: tuple[float, float, float, float]
    source_cells: frozenset[str]
    source_layer_keys: frozenset[str]


@dataclass(frozen=True)
class RasterLayout:
    tensor: np.ndarray
    channel_names: tuple[str, ...]
    bbox_um: tuple[float, float, float, float]
    value_scale: float = 1.0


def read_layout_library(contract: DesignContract) -> gdstk.Library:
    if not contract.source_path.is_file():
        raise FileNotFoundError(contract.source_path)
    reader = gdstk.read_oas if contract.source_format == "oas" else gdstk.read_gds
    return reader(str(contract.source_path))


def find_cell(library: gdstk.Library, name: str) -> gdstk.Cell:
    for cell in library.cells:
        if cell.name == name:
            return cell
    raise ValueError(f"Top cell {name!r} not found in design")


def _reference_matrix(reference: gdstk.Reference, offset: np.ndarray) -> np.ndarray:
    magnification = 1.0 if reference.magnification is None else reference.magnification
    rotation = 0.0 if reference.rotation is None else reference.rotation
    reflection = -1.0 if reference.x_reflection else 1.0
    cosine = float(np.cos(rotation))
    sine = float(np.sin(rotation))
    linear = np.asarray(
        [
            [cosine * magnification, -sine * magnification * reflection],
            [sine * magnification, cosine * magnification * reflection],
        ]
    )
    origin = np.asarray(reference.origin, dtype=np.float64) + offset
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = linear
    matrix[:2, 2] = origin
    return matrix


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack(
        (np.asarray(points, dtype=np.float64), np.ones(len(points), dtype=np.float64))
    )
    return (homogeneous @ matrix.T)[:, :2]


def _polygon_offsets(polygon: gdstk.Polygon) -> np.ndarray:
    repetition = polygon.repetition
    if repetition is None or repetition.size <= 1:
        return np.zeros((1, 2), dtype=np.float64)
    return np.asarray(repetition.get_offsets(), dtype=np.float64)


def _reference_offsets(reference: gdstk.Reference) -> np.ndarray:
    repetition = reference.repetition
    if repetition is None or repetition.size <= 1:
        return np.zeros((1, 2), dtype=np.float64)
    return np.asarray(repetition.get_offsets(), dtype=np.float64)


def _cell_polygons(cell: gdstk.Cell) -> Iterable[gdstk.Polygon]:
    yield from cell.polygons
    for path in cell.paths:
        yield from path.to_polygons()


def compile_design(contract: DesignContract) -> CompiledDesign:
    library = read_layout_library(contract)
    top = find_cell(library, contract.top_cell)
    polygons: list[CompiledPolygon] = []
    source_cells: set[str] = set()
    source_layers: set[str] = set()

    def walk(cell: gdstk.Cell, parent: np.ndarray, stack: tuple[str, ...]) -> None:
        if cell.name in stack:
            raise ValueError(
                f"Cyclic cell reference: {' -> '.join((*stack, cell.name))}"
            )
        if cell.name in contract.ignored_cells:
            return
        source_cells.add(cell.name)
        for polygon in _cell_polygons(cell):
            key = f"{polygon.layer}/{polygon.datatype}"
            source_layers.add(key)
            rule = contract.rule_for(cell.name, polygon.layer, polygon.datatype)
            if rule is None:
                if contract.unmapped_layer_policy == "ignore":
                    continue
                raise ValueError(
                    f"Unmapped layer {key} in source cell {cell.name} for design {contract.design_id}"
                )
            if rule.ignore:
                continue
            points = _transform_points(np.asarray(polygon.points), parent)
            offsets = _polygon_offsets(polygon) @ parent[:2, :2].T
            minimum = points.min(axis=0) + offsets.min(axis=0)
            maximum = points.max(axis=0) + offsets.max(axis=0)
            bbox = (
                float(minimum[0]),
                float(minimum[1]),
                float(maximum[0]),
                float(maximum[1]),
            )
            polygons.append(
                CompiledPolygon(
                    source_cell=cell.name,
                    layer=polygon.layer,
                    datatype=polygon.datatype,
                    points_um=points,
                    repetition_offsets_um=offsets,
                    bbox_um=bbox,
                    rule=rule,
                )
            )
        for reference in cell.references:
            child = reference.cell
            if not isinstance(child, gdstk.Cell):
                raise ValueError(
                    f"Unresolved reference from {cell.name}: {reference.cell_name}"
                )
            for offset in _reference_offsets(reference):
                local = _reference_matrix(reference, offset)
                walk(child, parent @ local, (*stack, cell.name))

    walk(top, np.eye(3, dtype=np.float64), ())
    raw_bbox = top.bounding_box()
    if raw_bbox is None:
        raise ValueError(f"Design top cell {top.name} has no geometry")
    source_bbox = (
        float(raw_bbox[0][0]),
        float(raw_bbox[0][1]),
        float(raw_bbox[1][0]),
        float(raw_bbox[1][1]),
    )
    return CompiledDesign(
        contract=contract,
        polygons=tuple(polygons),
        bbox_um=source_bbox,
        source_cells=frozenset(source_cells),
        source_layer_keys=frozenset(source_layers),
    )


def orientation_matrix(
    bbox_um: tuple[float, float, float, float], orientation: Orientation
) -> np.ndarray:
    left, bottom, right, top = bbox_um
    center = np.asarray(((left + right) * 0.5, (bottom + top) * 0.5))
    angle = np.deg2rad(orientation.rotate_deg % 360)
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    flip = np.diag(
        (-1.0 if orientation.flip_x else 1.0, -1.0 if orientation.flip_y else 1.0)
    )
    linear = np.asarray([[cosine, -sine], [sine, cosine]]) @ flip
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = linear
    matrix[:2, 2] = center - linear @ center
    return matrix


def orient_compiled_design(
    compiled: CompiledDesign, orientation: Orientation
) -> CompiledDesign:
    matrix = orientation_matrix(compiled.bbox_um, orientation)
    polygons: list[CompiledPolygon] = []
    for polygon in compiled.polygons:
        points = _transform_points(polygon.points_um, matrix)
        offsets = polygon.repetition_offsets_um @ matrix[:2, :2].T
        minimum = points.min(axis=0) + offsets.min(axis=0)
        maximum = points.max(axis=0) + offsets.max(axis=0)
        bbox = (
            float(minimum[0]),
            float(minimum[1]),
            float(maximum[0]),
            float(maximum[1]),
        )
        polygons.append(
            CompiledPolygon(
                source_cell=polygon.source_cell,
                layer=polygon.layer,
                datatype=polygon.datatype,
                points_um=points,
                repetition_offsets_um=offsets,
                bbox_um=bbox,
                rule=polygon.rule,
            )
        )
    left, bottom, right, top = compiled.bbox_um
    corners = _transform_points(
        np.asarray([[left, bottom], [right, bottom], [right, top], [left, top]]), matrix
    )
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)
    return CompiledDesign(
        contract=compiled.contract,
        polygons=tuple(polygons),
        bbox_um=(
            float(minimum[0]),
            float(minimum[1]),
            float(maximum[0]),
            float(maximum[1]),
        ),
        source_cells=compiled.source_cells,
        source_layer_keys=compiled.source_layer_keys,
    )


def _intersects(
    first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> bool:
    return not (
        first[2] < second[0]
        or first[0] > second[2]
        or first[3] < second[1]
        or (first[1] > second[3])
    )


def _channels_for_rule(
    rule: LayerRule,
    masks: Mapping[str, np.ndarray],
    role_channels: Mapping[str, str] | None,
) -> list[str]:
    if not role_channels:
        return [name for name in rule.channels if name in masks]
    resolved: list[str] = []
    for name in rule.channels:
        target = role_channels.get(f"{name}:{rule.geometry_role}", name)
        if target in masks:
            resolved.append(target)
    return resolved


def _points_px(
    points_um: np.ndarray,
    bbox_um: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> np.ndarray:
    height, width = image_shape
    left, bottom, right, top = bbox_um
    x = (points_um[:, 0] - left) / (right - left) * (width - 1)
    y = (top - points_um[:, 1]) / (top - bottom) * (height - 1)
    return np.round(np.column_stack((x, y))).astype(np.int32).reshape(-1, 1, 2)


def rasterize_design(
    compiled: CompiledDesign,
    bbox_um: tuple[float, float, float, float] | None = None,
    image_shape: tuple[int, int] = (1024, 1024),
    acquisition: AcquisitionContract | None = None,
    channels: tuple[str, ...] = OCCUPANCY_ORDER,
    include_edges: bool = True,
    supersample: int = 1,
    envelope_channels: frozenset[str] = frozenset(),
    role_channels: Mapping[str, str] | None = None,
) -> RasterLayout:
    allowed = CANONICAL_CHANNELS | set((role_channels or {}).values())
    unknown = set(channels) - allowed
    if unknown:
        raise ValueError(f"Unknown raster channels: {sorted(unknown)}")
    bbox = tuple(compiled.bbox_um if bbox_um is None else bbox_um)
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise ValueError(f"Invalid raster bbox: {bbox}")
    if len(image_shape) != 2 or min(image_shape) <= 0:
        raise ValueError(f"Invalid raster image shape: {image_shape}")
    scale = max(1, int(supersample))
    fine_shape = (image_shape[0] * scale, image_shape[1] * scale)
    masks = {channel: np.zeros(fine_shape, dtype=np.uint8) for channel in channels}
    disabled_layers = acquisition.disabled_layers if acquisition else frozenset()
    disabled_channels = acquisition.disabled_channels if acquisition else frozenset()
    additions: list[CompiledPolygon] = []
    subtractions: list[CompiledPolygon] = []
    for polygon in compiled.polygons:
        if polygon.layer_key in disabled_layers or not _intersects(
            polygon.bbox_um, bbox
        ):
            continue
        (subtractions if polygon.rule.operation == "subtract" else additions).append(
            polygon
        )
    for value, records in ((1, additions), (0, subtractions)):
        for polygon in records:
            base_minimum = polygon.points_um.min(axis=0)
            base_maximum = polygon.points_um.max(axis=0)
            for offset in polygon.repetition_offsets_um:
                repeated_bbox = (
                    float(base_minimum[0] + offset[0]),
                    float(base_minimum[1] + offset[1]),
                    float(base_maximum[0] + offset[0]),
                    float(base_maximum[1] + offset[1]),
                )
                if not _intersects(repeated_bbox, bbox):
                    continue
                points = _points_px(polygon.points_um + offset, bbox, fine_shape)
                for channel in _channels_for_rule(polygon.rule, masks, role_channels):
                    if channel not in disabled_channels:
                        cv2.fillPoly(masks[channel], [points], value)
    clip_mask = np.ones(fine_shape, dtype=np.uint8)
    if acquisition and acquisition.design_region:
        region = compiled.contract.regions.get(acquisition.design_region)
        if region is None:
            raise ValueError(f"Unknown design region: {acquisition.design_region}")
        clip_mask.fill(0)
        points = np.asarray(
            [
                [region.bbox_um[0], region.bbox_um[1]],
                [region.bbox_um[2], region.bbox_um[1]],
                [region.bbox_um[2], region.bbox_um[3]],
                [region.bbox_um[0], region.bbox_um[3]],
            ]
        )
        cv2.fillPoly(clip_mask, [_points_px(points, bbox, fine_shape)], 1)
    if (
        acquisition
        and acquisition.physical_extent
        and (acquisition.physical_extent.model == "polygon")
        and (len(acquisition.physical_extent.points_um) >= 3)
    ):
        extent_mask = np.zeros(fine_shape, dtype=np.uint8)
        points = np.asarray(acquisition.physical_extent.points_um)
        cv2.fillPoly(extent_mask, [_points_px(points, bbox, fine_shape)], 1)
        clip_mask &= extent_mask
    for channel in masks:
        masks[channel] &= clip_mask
    value_scale = 1.0
    if scale > 1:
        value_scale = 255.0
        for channel, mask in masks.items():
            blocks = mask.reshape(image_shape[0], scale, image_shape[1], scale)
            coverage = blocks.mean(axis=(1, 3)) * 255.0
            if channel in envelope_channels:
                coverage = np.where(coverage > 0.0, 255.0, 0.0)
            masks[channel] = np.round(coverage).astype(np.uint8)
    names = tuple(channels)
    arrays = [masks[name] for name in names]
    if include_edges:
        for source in EDGE_SOURCES:
            if source in masks:
                names += (f"{source}_edge",)
                arrays.append(binary_edge(masks[source]))
    return RasterLayout(
        tensor=np.stack(arrays, axis=0),
        channel_names=names,
        bbox_um=bbox,
        value_scale=value_scale,
    )
