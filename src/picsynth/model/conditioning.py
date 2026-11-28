"""Shared visible-surface conditioning for paired training and inference."""
from __future__ import annotations

import numpy as np

from picsynth.model.features import (
    DIE_CHANNEL_NAMES, GRATING_CHANNEL_NAMES, render_die_channels,
    render_edge_channels, render_grating_param_channels,
)
from picsynth.model.tensor import coordinate_channels


POLICIES = ("opaque_metal", "nominal")
BURIED_CHANNELS = ("structure", "structure_outline", "grating")


def visible_occupancy(stored, names, policy="opaque_metal"):
    """Resolve pixel visibility without modifying a cached array or class target.

    The nominal target paints metal at any nonzero coverage. Apply the same
    conservative pixel rule to optical conditioning, BEFORE deriving edges/G4.
    Fractional metal-edge pixels cannot identify subpixel layer intersection
    from separately cached coverages, so they are treated as metal as well.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown conditioning policy: {policy}")
    if stored.ndim != 3 or len(names) != stored.shape[0] or len(set(names)) != len(names):
        raise ValueError("Expected CxHxW occupancy with unique channel names")
    if policy == "nominal" or "metal" not in names:
        return stored
    covered = stored[list(names).index("metal")] > 0
    if not covered.any():
        return stored
    result = stored.copy()
    for name in BURIED_CHANNELS:
        if name in names:
            result[list(names).index(name)][covered] = 0
    return result


def assemble_conditioning(stored, stored_names, frame, box, channel_names, policy="opaque_metal"):
    """Build the canonical tensor from the same visible occupancy in every path."""
    names = tuple(channel_names)
    if names[-2:] != ("fov_x", "fov_y"):
        raise ValueError("Expected final full-frame coordinate channels")
    left, top, right, bottom = box
    shape = (bottom-top, right-left)
    if stored.shape[-2:] != shape:
        raise ValueError("Occupancy crop shape and box differ")
    visible = visible_occupancy(stored, stored_names, policy)
    arrays = dict(zip(stored_names, visible))
    edges = tuple(n for n in names if n.endswith("_edge"))
    arrays.update(render_edge_channels(visible, stored_names, edges))
    arrays.update(render_die_channels(shape, box, frame.get("facet_segments_px") or []))
    arrays.update(render_grating_param_channels(shape, box,
        arrays.get("grating", np.zeros(shape, dtype=np.uint8)), frame.get("grating_couplers_px") or []))
    fixed = set(DIE_CHANNEL_NAMES) | set(GRATING_CHANNEL_NAMES)
    value_scale = float(frame.get("value_scale", 1) or 1)
    planes = [arrays[n].astype(np.float32)/(255.0 if n in fixed else value_scale) for n in names[:-2]]
    coords = coordinate_channels(int(frame["height"]), int(frame["width"]), box)
    return np.ascontiguousarray(np.concatenate((np.stack(planes), coords)))
