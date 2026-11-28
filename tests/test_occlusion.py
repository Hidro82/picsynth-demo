"""Metal occlusion and fractional coverage."""
from pathlib import Path

import gdstk
import numpy as np
import pytest
import yaml

from picsynth.data.schema import compile_geometry, load_design, render_frame
from picsynth.model.features import render_edge_channels


@pytest.fixture
def scene(tmp_path):
    lib = gdstk.Library()
    cell = lib.new_cell("TEST")
    for layer in (1, 2, 3):
        cell.add(gdstk.rectangle((2, 10), (28, 14), layer=layer))
    cell.add(gdstk.rectangle((8.25, 4), (23.25, 24), layer=4))
    lib.write_gds(str(tmp_path / "test.gds"))
    d = dict(schema="picsynth.generator_design.v1", id="test", layout="test.gds",
             top_cell="TEST", layers={f"{i}/0": {"channels": [n]} for i, n in
             enumerate(("structure", "structure_outline", "grating", "metal"), 1)})
    path = tmp_path / "design.yaml"
    path.write_text(yaml.safe_dump(d))
    design = compile_geometry(load_design(path))
    frame = dict(id="test", size_px=[32, 32], supersample=4,
                 transform_um_to_px=[[1, 0, 0], [0, 1, 0]])
    return design, frame


@pytest.mark.parametrize("supersample", [1, 4])
def test_opaque_metal_removes_buried_geometry_and_edges(scene, supersample):
    design, frame = scene
    nominal, names, scale = render_frame(design, {**frame, "supersample": supersample})
    visible, _, _ = render_frame(design, {**frame, "supersample": supersample,
                                         "occlusion_policy": "opaque_metal"})
    metal = names.index("metal")
    assert np.array_equal(nominal[metal], visible[metal])
    inside = nominal[metal] == scale
    for name in ("structure", "structure_outline", "grating"):
        i = names.index(name)
        assert nominal[i][inside].any()
        assert not visible[i][inside].any()
        assert np.array_equal(nominal[i][nominal[metal] == 0], visible[i][nominal[metal] == 0])
    edges = render_edge_channels(visible, names, ("structure_edge", "structure_outline_edge"))
    assert all(not a[7:22, 11:21].any() for a in edges.values())


def test_subpixel_visibility_is_resolved_before_averaging(scene):
    design, frame = scene
    a, names, _ = render_frame(design, {**frame, "occlusion_policy": "opaque_metal"})
    metal, core = (a[names.index(n)].astype(int) for n in ("metal", "structure"))
    partial = (metal > 0) & (metal < 255) & (core > 0)
    assert partial.any()
    assert (core + metal).max() <= 256  # uint8 INTER_AREA rounding


def test_removed_metal_reveals_structure_and_nominal_is_unchanged(scene):
    design, frame = scene
    a, names, _ = render_frame(design, frame)
    explicit, _, _ = render_frame(design, {**frame, "occlusion_policy": "nominal"})
    assert np.array_equal(a, explicit)
    for extra in ({"disabled_channels": ["metal"]}, {"annotation": {"exclusions_um": [
            {"polygon": [[0, 0], [31, 0], [31, 31], [0, 31]], "channels": ["metal"]}]}}):
        b, _, _ = render_frame(design, {**frame, **extra, "occlusion_policy": "opaque_metal"})
        assert not b[names.index("metal")].any()
        assert np.array_equal(a[names.index("structure")], b[names.index("structure")])
    with pytest.raises(ValueError, match="occlusion policy"):
        render_frame(design, {**frame, "occlusion_policy": "transparent"})
