"""Apply a supplied registration transform and rasterize occupancy with physical clipping."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
import cv2
import numpy as np
from picsynth.data.geometry_types import AcquisitionContract, Orientation
from picsynth.data.geometry import (
    CompiledDesign,
    OCCUPANCY_ORDER,
    orientation_matrix,
    orient_compiled_design,
)


@dataclass(frozen=True)
class SimilarityFit:
    matrix: np.ndarray
    scale_px_per_um: float
    fine_rotation_deg: float
    rms_px: float
    route_matrix: np.ndarray | None = None

    @property
    def effective_route_matrix(self) -> np.ndarray:
        if self.route_matrix is not None:
            return self.route_matrix
        return self.matrix[:, :2]


def oriented_points(
    points_um: np.ndarray,
    design_bbox_um: tuple[float, float, float, float],
    orientation: Orientation,
) -> np.ndarray:
    matrix = orientation_matrix(design_bbox_um, orientation)
    homogeneous = np.column_stack(
        (
            np.asarray(points_um, dtype=np.float64),
            np.ones(len(points_um), dtype=np.float64),
        )
    )
    return (homogeneous @ matrix.T)[:, :2]


def project_oriented_points(
    local_oriented_um: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    linear = np.asarray(matrix, dtype=np.float64)[:, :2]
    translation = np.asarray(matrix, dtype=np.float64)[:, 2]
    return np.asarray(local_oriented_um, dtype=np.float64) @ linear.T + translation


def project_design_points(
    points_um: np.ndarray,
    route_position_um: tuple[float, float],
    fit: SimilarityFit,
    design_bbox_um: tuple[float, float, float, float],
    orientation: Orientation,
) -> np.ndarray:
    oriented = oriented_points(points_um, design_bbox_um, orientation)
    projected = project_oriented_points(oriented, fit.matrix)
    route = np.asarray(route_position_um, dtype=np.float64)
    return projected - route @ fit.effective_route_matrix.T


def _bbox_intersects(
    first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> bool:
    return not (
        first[2] < second[0]
        or first[0] > second[2]
        or first[3] < second[1]
        or (first[1] > second[3])
    )


def _channels_for_rule(
    rule: Any, masks: Mapping[str, np.ndarray], role_channels: Mapping[str, str] | None
) -> list[str]:
    declared = [name for name in rule.channels if name in masks]
    if not role_channels:
        return declared
    resolved: list[str] = []
    for name in rule.channels:
        target = role_channels.get(f"{name}:{rule.geometry_role}", name)
        if target in masks:
            resolved.append(target)
    return resolved


def render_registered_occupancy(
    compiled: CompiledDesign,
    acquisition: AcquisitionContract,
    fit: SimilarityFit,
    route_position_um: tuple[float, float],
    image_shape: tuple[int, int],
    physical_extent_um: list[tuple[float, float]] | None = None,
    geometry_exceptions: dict[str, list[tuple[float, float]]] | None = None,
    channels: tuple[str, ...] = OCCUPANCY_ORDER,
    oriented_compiled: CompiledDesign | None = None,
    supersample: int = 1,
    envelope_channels: frozenset[str] = frozenset(),
    role_channels: Mapping[str, str] | None = None,
    occlusion_policy: str = "nominal",
) -> tuple[np.ndarray, tuple[str, ...]]:
    if occlusion_policy not in {"nominal", "opaque_metal"}:
        raise ValueError(f"Unknown occlusion policy: {occlusion_policy}")
    if occlusion_policy == "opaque_metal" and "metal" not in channels:
        raise ValueError("opaque_metal requires the metal occupancy channel")
    height, width = image_shape
    scale = max(1, int(supersample))
    oriented = oriented_compiled or orient_compiled_design(
        compiled, acquisition.orientation
    )
    inverse = np.linalg.inv(fit.matrix[:, :2])
    route = np.asarray(route_position_um, dtype=np.float64)
    route_image = route @ fit.effective_route_matrix.T
    corners = np.asarray(
        [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ]
    )
    design_corners = (corners - fit.matrix[:, 2] + route_image) @ inverse.T
    minimum = design_corners.min(axis=0)
    maximum = design_corners.max(axis=0)
    fov_bbox = (
        float(minimum[0]),
        float(minimum[1]),
        float(maximum[0]),
        float(maximum[1]),
    )
    masks = {
        channel: np.zeros((height * scale, width * scale), dtype=np.uint8)
        for channel in channels
    }
    fill_value = 255 if scale > 1 else 1
    additions = []
    subtractions = []
    for polygon in oriented.polygons:
        if polygon.layer_key in acquisition.disabled_layers or not _bbox_intersects(
            polygon.bbox_um, fov_bbox
        ):
            continue
        target = subtractions if polygon.rule.operation == "subtract" else additions
        target.append(polygon)
    linear = fit.matrix[:, :2]
    translation = fit.matrix[:, 2]
    for value, records in ((fill_value, additions), (0, subtractions)):
        for polygon in records:
            base_minimum = polygon.points_um.min(axis=0)
            base_maximum = polygon.points_um.max(axis=0)
            targets = _channels_for_rule(polygon.rule, masks, role_channels)
            if not targets:
                continue
            for offset in polygon.repetition_offsets_um:
                bbox = (
                    float(base_minimum[0] + offset[0]),
                    float(base_minimum[1] + offset[1]),
                    float(base_maximum[0] + offset[0]),
                    float(base_maximum[1] + offset[1]),
                )
                if not _bbox_intersects(bbox, fov_bbox):
                    continue
                points = (
                    (polygon.points_um + offset) @ linear.T + translation - route_image
                )
                points_px = np.round(points * scale).astype(np.int32).reshape(-1, 1, 2)
                for channel in targets:
                    if channel not in acquisition.disabled_channels:
                        cv2.fillPoly(masks[channel], [points_px], value)
    clip = np.ones((height * scale, width * scale), dtype=np.uint8)
    raw_clip_points: list[tuple[float, float]] = []
    if acquisition.design_region:
        region = compiled.contract.regions[acquisition.design_region]
        raw_clip_points = [
            (region.bbox_um[0], region.bbox_um[1]),
            (region.bbox_um[2], region.bbox_um[1]),
            (region.bbox_um[2], region.bbox_um[3]),
            (region.bbox_um[0], region.bbox_um[3]),
        ]
    if physical_extent_um and len(physical_extent_um) >= 3:
        raw_clip_points = list(physical_extent_um)
    elif (
        acquisition.physical_extent
        and acquisition.physical_extent.model == "polygon"
        and (len(acquisition.physical_extent.points_um) >= 3)
    ):
        raw_clip_points = list(acquisition.physical_extent.points_um)
    if raw_clip_points:
        clip.fill(0)
        points = project_design_points(
            np.asarray(raw_clip_points),
            route_position_um,
            fit,
            compiled.bbox_um,
            acquisition.orientation,
        )
        cv2.fillPoly(clip, [np.round(points * scale).astype(np.int32)], 1)
        for mask in masks.values():
            mask *= clip
    exception_channels = {
        str(item["exception_id"]): tuple(item.get("channels", []))
        for item in acquisition.raw.get("geometry_exceptions", [])
    }
    for exception_id, points_um in (geometry_exceptions or {}).items():
        if len(points_um) < 3:
            continue
        points = project_design_points(
            np.asarray(points_um),
            route_position_um,
            fit,
            compiled.bbox_um,
            acquisition.orientation,
        )
        points_px = np.round(points * scale).astype(np.int32)
        for channel in exception_channels.get(
            exception_id, ("structure", "grating", "metal")
        ):
            if channel in masks:
                cv2.fillPoly(masks[channel], [points_px], 0)
    # Resolve visibility on the shared subpixel grid, AFTER layer subtraction,
    # die clipping and metal exclusions, BEFORE coverage reduction or edges/G4.
    # Multiplying separately downsampled coverages loses subpixel alignment.
    # Use the same raster occlusion policy for training and inference inputs.
    if occlusion_policy == "opaque_metal":
        covered = masks["metal"] > 0
        for name in ("structure", "structure_outline", "grating"):
            if name in masks:
                masks[name][covered] = 0
    if scale > 1:
        for name, mask in masks.items():
            coverage = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
            if name in envelope_channels:
                coverage = np.where(coverage >= 128, 255, 0).astype(np.uint8)
            masks[name] = coverage
    return (np.stack([masks[name] for name in channels]), tuple(channels))
