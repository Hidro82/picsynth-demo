"""No hidden structure, boundaries or grating descriptors may enter conditioning."""
import numpy as np
import pytest
from picsynth.model.conditioning import assemble_conditioning, visible_occupancy
from picsynth.model.tensor import STORED, ORDER


def scene():
    a = np.zeros((8, 32, 32), dtype=np.uint8)
    for name in ("structure", "structure_outline", "grating"):
        a[STORED.index(name), 12:16, 2:30] = 255
    a[STORED.index("metal"), 5:25, 10:22] = 255
    frame = dict(width=64, height=64, value_scale=255,
        grating_couplers_px=[dict(centroid=[14, 14], pitch_norm=.4, dir_sin2t=0., dir_cos2t=1., duty=.5)])
    return a, frame


def test_buried_counterfactual_cannot_reach_any_plane():
    a, frame = scene(); before = a.copy()
    changed = a.copy(); covered = a[STORED.index("metal")] > 0
    for name in ("structure", "structure_outline", "grating"):
        changed[STORED.index(name)][covered] = 255-changed[STORED.index(name)][covered]
    actual = assemble_conditioning(a, STORED, frame, (0, 0, 32, 32), ORDER)
    alternate = assemble_conditioning(changed, STORED, frame, (0, 0, 32, 32), ORDER)
    assert np.array_equal(actual, alternate)
    assert np.array_equal(a, before)
    for name in ("structure", "structure_outline", "grating", "structure_edge", "grating_edge", "structure_outline_edge", *ORDER[16:20]):
        assert not actual[ORDER.index(name), 8:22, 13:19].any()


def test_no_metal_is_bit_identical_and_policy_is_explicit():
    a, frame = scene(); a[STORED.index("metal")] = 0
    args = (a, STORED, frame, (0, 0, 32, 32), ORDER)
    assert np.array_equal(assemble_conditioning(*args), assemble_conditioning(*args, policy="nominal"))
    with pytest.raises(ValueError, match="conditioning policy"):
        assemble_conditioning(*args, policy="transparent")


@pytest.mark.parametrize("coverage", [1, 16, 128, 255])
def test_fractional_metal_follows_target_pixel_priority(coverage):
    a, _ = scene(); a[STORED.index("metal"), 5:25, 10:22] = coverage
    result = visible_occupancy(a, STORED)
    assert not result[STORED.index("structure"), 5:25, 10:22].any()
    assert np.array_equal(result[STORED.index("metal")], a[STORED.index("metal")])
