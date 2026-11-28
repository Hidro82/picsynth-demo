"""Stored mask I/O and full-frame coordinate planes."""

from __future__ import annotations
import io
import zipfile
from pathlib import Path
import cv2
import numpy as np
from numpy.lib import format as npy_format

DATASET_SCHEMA = "picsynth.layout_tensor_dataset.v1"
from picsynth.model.features import derived_channel_names

STORED = (
    "dummy_fill",
    "grating",
    "lithography_marker",
    "metal",
    "oxide_opening",
    "structure",
    "structure_outline",
    "text",
)
ORDER = STORED + derived_channel_names(STORED) + ("fov_x", "fov_y")
NUMERIC = (
    "route_x_over_fov",
    "route_y_over_fov",
    "metal_present",
    "background_r",
    "background_g",
    "background_b",
)


def binary_edge(mask: np.ndarray) -> np.ndarray:
    source = np.asarray(mask, dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    dilated = cv2.dilate(source, kernel, iterations=1)
    eroded = cv2.erode(source, kernel, iterations=1)
    return (dilated != eroded).astype(np.uint8)


def coordinate_channels(
    height: int, width: int, box: tuple[int, int, int, int] | None = None
) -> np.ndarray:
    left, top, right, bottom = box or (0, 0, width, height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Invalid coordinate box {box} for {width}x{height}")
    xs = np.arange(left, right, dtype=np.float32)
    ys = np.arange(top, bottom, dtype=np.float32)
    xs = xs / max(1, width - 1) * 2.0 - 1.0
    ys = ys / max(1, height - 1) * 2.0 - 1.0
    xx = np.broadcast_to(xs[None, :], (bottom - top, right - left))
    yy = np.broadcast_to(ys[:, None], (bottom - top, right - left))
    return np.stack((xx, yy), axis=0).astype(np.float32, copy=False)


def validate_stored_layout(layout: np.ndarray, channel_names: tuple[str, ...]) -> None:
    if layout.dtype != np.uint8:
        raise ValueError(f"Stored layout must be uint8, got {layout.dtype}")
    if layout.ndim != 3:
        raise ValueError(f"Stored layout must be CxHxW, got {layout.shape}")
    if layout.shape[0] != len(channel_names):
        raise ValueError(
            f"Stored layout has {layout.shape[0]} channels, expected {len(channel_names)}"
        )


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    npy_format.write_array(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def write_layout_npz(
    path: str | Path, layout: np.ndarray, channel_names: tuple[str, ...]
) -> None:
    path = Path(path)
    validate_stored_layout(layout, channel_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "layout.npy": np.ascontiguousarray(layout),
        "channel_names.npy": np.asarray(channel_names, dtype="U64"),
    }
    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 384 << 16
            archive.writestr(
                info, _npy_bytes(array), compress_type=zipfile.ZIP_DEFLATED
            )


def read_layout_npz(path: str | Path) -> tuple[np.ndarray, tuple[str, ...]]:
    with np.load(Path(path), allow_pickle=False) as archive:
        layout = np.asarray(archive["layout"], dtype=np.uint8)
        names = tuple((str(value) for value in archive["channel_names"].tolist()))
    validate_stored_layout(layout, names)
    return (layout, names)
