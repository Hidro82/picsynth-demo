"""Named fixed-capacity input ablations; no model or GPU initialization."""
from picsynth.model.features import DIE_CHANNEL_NAMES, EDGE_SOURCE_CHANNELS

CONTEXT_ABLATIONS = {
    "full_no_grating_no_edges": tuple(f"{name}_edge" for name in EDGE_SOURCE_CHANNELS),
    "full_no_grating_no_die": DIE_CHANNEL_NAMES,
    "full_no_grating_no_position": ("fov_x", "fov_y"),
}
LAYOUT_INPUT_MODES = ("full", "binary", "union", "semantic", "semantic_grating", "full_no_grating", *CONTEXT_ABLATIONS)
RESEARCH_MODES = ("full", "semantic", "semantic_grating", "full_no_grating", *CONTEXT_ABLATIONS)
