"""Crop-local edge, physical-boundary and grating-parameter planes (channels 8 through 19)."""

from __future__ import annotations
from typing import Any, Sequence
import cv2
import numpy as np

EDGE_SOURCE_CHANNELS = ("structure", "grating", "metal", "structure_outline")
DIE_CHANNEL_NAMES = (
    "die_inside",
    "facet_polished_prox",
    "facet_diced_prox",
    "facet_metal_damaged_prox",
)
GRATING_CHANNEL_NAMES = (
    "grating_pitch_norm",
    "grating_dir_sin2t",
    "grating_dir_cos2t",
    "grating_duty",
)
_PROX_FACET = {
    "facet_polished_prox": "polished",
    "facet_diced_prox": "diced",
    "facet_metal_damaged_prox": "metal_damaged",
}
DEFAULT_MAX_PROX_PX = 130.0
DEFAULT_MAX_COUPLER_MATCH_PX = 60.0


def derived_channel_names(stored_names: Sequence[str]) -> tuple[str, ...]:
    edges = tuple(
        (f"{name}_edge" for name in EDGE_SOURCE_CHANNELS if name in stored_names)
    )
    return edges + DIE_CHANNEL_NAMES + GRATING_CHANNEL_NAMES


def morphological_gradient(mask: np.ndarray) -> np.ndarray:
    source = np.asarray(mask, dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(source, kernel, iterations=1)
    eroded = cv2.erode(source, kernel, iterations=1)
    return cv2.subtract(dilated, eroded)


def render_edge_channels(
    stored_crop: np.ndarray, stored_names: Sequence[str], requested: Sequence[str]
) -> dict[str, np.ndarray]:
    index_by_name = {name: index for index, name in enumerate(stored_names)}
    result: dict[str, np.ndarray] = {}
    for name in requested:
        if not name.endswith("_edge"):
            raise ValueError(f"Not an edge channel name: {name!r}")
        source = name[: -len("_edge")]
        index = index_by_name.get(source)
        if index is None:
            result[name] = np.zeros(stored_crop.shape[-2:], dtype=np.uint8)
            continue
        result[name] = morphological_gradient(stored_crop[index])
    return result


def _polygon_from_segments(segments: Sequence[dict[str, Any]]) -> np.ndarray | None:
    if not segments:
        return None
    points = np.asarray([segment["start"] for segment in segments], dtype=np.float64)
    if len(points) < 3:
        return None
    return points


def render_die_channels(
    crop_shape: tuple[int, int],
    box: tuple[int, int, int, int],
    facet_segments_px: Sequence[dict[str, Any]],
    max_prox_px: float = DEFAULT_MAX_PROX_PX,
) -> dict[str, np.ndarray]:
    """Rasterize physical die extent and edge-type proximity; these are distinct from structure outlines."""
    height, width = crop_shape
    left, top, _right, _bottom = box
    channels = {
        name: np.zeros((height, width), dtype=np.uint8) for name in DIE_CHANNEL_NAMES
    }
    polygon = _polygon_from_segments(facet_segments_px)
    if polygon is not None:
        shifted = np.round(polygon - np.asarray([left, top])).astype(np.int32)
        cv2.fillPoly(channels["die_inside"], [shifted], 255)
    for channel_name, facet_type in _PROX_FACET.items():
        matching = [seg for seg in facet_segments_px if seg.get("facet") == facet_type]
        if not matching:
            continue
        lines = np.full((height, width), 255, dtype=np.uint8)
        for segment in matching:
            start = (
                int(round(segment["start"][0] - left)),
                int(round(segment["start"][1] - top)),
            )
            end = (
                int(round(segment["end"][0] - left)),
                int(round(segment["end"][1] - top)),
            )
            cv2.line(lines, start, end, 0, thickness=1)
        if lines.min() == 255:
            continue
        distance = cv2.distanceTransform(lines, cv2.DIST_L2, 5)
        proximity = np.clip(1.0 - distance / max_prox_px, 0.0, 1.0)
        channels[channel_name] = np.round(proximity * 255.0).astype(np.uint8)
    return channels


def render_grating_param_channels(
    crop_shape: tuple[int, int],
    box: tuple[int, int, int, int],
    grating_mask_crop: np.ndarray,
    grating_couplers_px: Sequence[dict[str, Any]],
    max_match_px: float = DEFAULT_MAX_COUPLER_MATCH_PX,
) -> dict[str, np.ndarray]:
    """Assign supplied coupler parameters to nearest crop-local occupancy components; no pitch estimation."""
    height, width = crop_shape
    left, top, _right, _bottom = box
    channels = {
        name: np.zeros((height, width), dtype=np.uint8)
        for name in GRATING_CHANNEL_NAMES
    }
    if not grating_couplers_px or not np.any(grating_mask_crop):
        return channels
    binary = (np.asarray(grating_mask_crop) > 0).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if count <= 1:
        return channels
    coupler_centroids = np.asarray(
        [
            [c["centroid"][0] - left, c["centroid"][1] - top]
            for c in grating_couplers_px
        ],
        dtype=np.float64,
    )

    def encode(value: float, low: float, high: float) -> int:
        fraction = (float(value) - low) / (high - low)
        return int(round(np.clip(fraction, 0.0, 1.0) * 255.0))

    for label in range(1, count):
        component_mask = labels == label
        ys, xs = np.nonzero(component_mask)
        centroid = np.asarray([xs.mean(), ys.mean()])
        distances = np.linalg.norm(coupler_centroids - centroid, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] > max_match_px:
            continue
        coupler = grating_couplers_px[nearest]
        channels["grating_pitch_norm"][component_mask] = encode(
            coupler["pitch_norm"], 0.0, 1.0
        )
        channels["grating_dir_sin2t"][component_mask] = encode(
            coupler["dir_sin2t"], -1.0, 1.0
        )
        channels["grating_dir_cos2t"][component_mask] = encode(
            coupler["dir_cos2t"], -1.0, 1.0
        )
        channels["grating_duty"][component_mask] = encode(coupler["duty"], 0.0, 1.0)
    return channels
