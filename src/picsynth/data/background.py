"""Background image loading and sampling."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image
from picsynth.model.tensor import read_layout_npz

MIN_BACKGROUND_FRACTION = 0.05


def measure_background_rgb(
    real_image_path: str | Path,
    layout_npz_path: str | Path,
    stored_channel_names: tuple[str, ...] | None = None,
    downscale: int = 8,
) -> tuple[float, float, float]:
    downscale = max(1, int(downscale))
    layout, layout_names = read_layout_npz(layout_npz_path)
    if stored_channel_names is not None:
        selected = [
            layout_names.index(name)
            for name in stored_channel_names
            if name in layout_names
        ]
        if selected:
            layout = layout[selected]
    foreground = np.any(layout != 0, axis=0)
    with Image.open(real_image_path) as handle:
        handle.draft("RGB", (handle.width // downscale, handle.height // downscale))
        image = np.asarray(handle.convert("RGB"), dtype=np.float32)
    mask = foreground
    if mask.shape != image.shape[:2]:
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_image = mask_image.resize(
            (image.shape[1], image.shape[0]), resample=Image.Resampling.NEAREST
        )
        mask = np.asarray(mask_image, dtype=bool)
    background_mask = ~mask
    if background_mask.mean() < MIN_BACKGROUND_FRACTION:
        background_mask = np.ones_like(background_mask)
    pixels = image[background_mask]
    median_rgb = np.median(pixels, axis=0)
    normalized = median_rgb / 127.5 - 1.0
    return (float(normalized[0]), float(normalized[1]), float(normalized[2]))
