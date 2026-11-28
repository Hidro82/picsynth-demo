"""Portable input tests: no training, checkpoint loading or weight downloads."""

from pathlib import Path
import importlib.util
import hashlib
import json
import copy
import numpy as np
import pytest
import yaml
from picsynth.data.schema import (
    read_yaml,
    merge,
    load_design,
    compile_geometry,
    render_frame,
    projected_annotations,
)
from picsynth.model.tensor import STORED, ORDER
from picsynth.data.prepare import compile_dataset
from picsynth.model.tensor import read_layout_npz

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("portable")
    spec = importlib.util.spec_from_file_location(
        "demo_builder", ROOT / "tests/fixtures/procedural/make_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.build(root / "demo")
    manifest = compile_dataset(dataset, root / "prepared")
    return root, dataset, manifest


def rewritten(demo, tmp_path, change):
    _, dataset, _ = demo
    d = read_yaml(dataset)
    for f in d["frames"]:
        f["image"] = str(dataset.parent / f["image"])
    d["designs"] = {k: str(dataset.parent / v) for k, v in d["designs"].items()}
    change(d)
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


def test_manifest_and_nonbinary_coverage(demo):
    _, dataset, path = demo
    d = json.loads(path.read_text())
    contract = load_design(dataset.parent / "design.yaml")
    assert d["source_fingerprints"] == {
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "designs": {contract.design_id: {
            "definition_sha256": hashlib.sha256(contract.path.read_bytes()).hexdigest(),
            "layout_sha256": hashlib.sha256(contract.source_path.read_bytes()).hexdigest(),
        }},
    }
    assert tuple(d["channels"]["order"]) == ORDER
    assert [len(d["splits"][s]) for s in ("train", "validation", "test")] == [8, 1, 1]
    f = d["frames"]["frame_00"]
    layout, names = read_layout_npz(f["layout_file"])
    assert names == STORED and layout.shape == (8, 320, 320)
    assert np.any((layout > 0) & (layout < 255))
    assert set(np.unique(layout[STORED.index("grating")])) <= {0, 255}
    assert f["numeric_valid"] == [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert all(-1 <= v <= 1 for v in f["numeric"][3:])


def test_cached_layout_rejects_new_visibility_policy(demo, tmp_path):
    _, _, manifest = demo
    prepared = json.loads(manifest.read_text())

    def change(d):
        d["defaults"].pop("supersample", None)
        d["defaults"]["annotation"].pop("boundary_um", None)
        d["defaults"]["annotation"].pop("facet_types", None)
        for frame in d["frames"]:
            cached = prepared["frames"][frame["id"]]
            frame["occupancy"] = {"path": cached["layout_file"], "value_scale": 255}
            frame["occlusion_policy"] = "opaque_metal"

    path = rewritten(demo, tmp_path, change)
    with pytest.raises(ValueError, match="Cached occupancy cannot"):
        compile_dataset(path, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_transform_facets_and_grating_direction():
    frame = {
        "transform_um_to_px": [[0.0, -2.0, 10.0], [2.0, 0.0, 20.0]],
        "annotation": {
            "boundary_um": [[0, 0], [2, 0], [2, 2], [0, 2]],
            "facet_types": ["polished", "diced", "metal_damaged", "unobserved"],
            "couplers_um": [
                {"centroid": [1, 1], "pitch_um": 0.63, "angle_deg": 0.0, "duty": 0.4}
            ],
        },
    }
    segments, couplers = projected_annotations(frame)
    assert segments[0]["start"] == [10.0, 20.0] and segments[0]["end"] == [10.0, 24.0]
    assert couplers[0]["centroid"] == [8.0, 22.0]
    assert couplers[0]["pitch_norm"] == pytest.approx(0.315)
    assert couplers[0]["dir_cos2t"] == pytest.approx(-1.0)


def test_registered_raster_location_and_clipping(demo):
    _, path, _ = demo
    d = read_yaml(path)
    f = merge(d["defaults"], d["frames"][0])
    design = compile_geometry(load_design(path.parent / "design.yaml"))
    a, _, _ = render_frame(design, f)
    assert a[STORED.index("metal"), 160, 60] == 255
    shifted = copy.deepcopy(f)
    shifted["transform_um_to_px"][0][2] += 9
    b, _, _ = render_frame(design, shifted)
    assert np.array_equal(a[:, :, 0:-9], b[:, :, 9:])
    clipped = copy.deepcopy(f)
    clipped["annotation"]["boundary_um"] = [[0, 0], [40, 0], [40, 320], [0, 320]]
    c, _, _ = render_frame(design, clipped)
    assert c[:, :, 42:].sum() == 0
    excluded = copy.deepcopy(f)
    excluded["annotation"]["exclusions_um"] = [
        {
            "polygon": [[40, 120], [110, 120], [110, 190], [40, 190]],
            "channels": ["metal"],
        }
    ]
    e, _, _ = render_frame(design, excluded)
    assert e[STORED.index("metal")].sum() == 0
    assert np.array_equal(a[STORED.index("structure")], e[STORED.index("structure")])


def test_legacy_roundtrip_and_loader(demo, tmp_path):
    torch = pytest.importorskip("torch")
    from picsynth.data.import_manifest import import_manifest
    from picsynth.model.dataset import LayoutCropDataset

    _, _, original = demo
    ids = ["frame_00", "frame_08"]
    simple = import_manifest(original, tmp_path / "local.yaml", ids)
    compiled = compile_dataset(simple, tmp_path / "converted")
    assert json.loads(compiled.read_text())["source_fingerprints"]["designs"] == {}
    a = LayoutCropDataset(
        original,
        "train",
        crop_size=256,
        patches_per_frame=2,
        deterministic=True,
        seed=42,
        facet_probability=0.5,
    )
    b = LayoutCropDataset(
        compiled,
        "train",
        crop_size=256,
        patches_per_frame=2,
        deterministic=True,
        seed=42,
        facet_probability=0.5,
    )
    for i in range(2):
        left, right = a[i], b[i]
        for key in left:
            assert (
                torch.equal(left[key], right[key])
                if torch.is_tensor(left[key])
                else left[key] == right[key]
            )
        assert left["layout"].shape == (22, 256, 256)
        assert torch.isfinite(left["layout"]).all()


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "split_overlap",
        "singular",
        "label",
        "typo",
        "missing_numeric",
        "bad_size",
        "facet_count",
    ],
)
def test_invalid_inputs_fail(demo, tmp_path, case):
    def change(d):
        if case == "duplicate":
            d["frames"][1]["id"] = d["frames"][0]["id"]
        elif case == "split_overlap":
            d["frames"][8]["image"] = d["frames"][0]["image"]
        elif case == "singular":
            d["frames"][0]["transform_um_to_px"] = [[0, 0, 0], [0, 0, 0]]
        elif case == "label":
            d["defaults"]["imaging"]["color"] = "misspelled"
        elif case == "typo":
            d["defaults"]["illumintaion"] = "normal"
        elif case == "missing_numeric":
            del d["defaults"]["imaging"]["numeric"]["metal_present"]
        elif case == "bad_size":
            d["frames"][0]["size_px"] = [123, 321]
        elif case == "facet_count":
            d["defaults"]["annotation"]["facet_types"] = ["diced"]

    with pytest.raises((ValueError, KeyError)):
        compile_dataset(rewritten(demo, tmp_path, change), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_no_overwrite(demo):
    root, path, _ = demo
    with pytest.raises(FileExistsError):
        compile_dataset(path, root / "prepared")


def test_semantic_adapter_preserves_coverage_only():
    torch = pytest.importorskip("torch")
    from picsynth.model.architecture import LayoutInputAdapter

    x = torch.rand(1, 22, 8, 8)
    semantic = LayoutInputAdapter(22, "semantic", ORDER)(x)
    assert torch.equal(semantic[:, :8], x[:, :8])
    assert torch.count_nonzero(semantic[:, 8:]) == 0
    assert torch.equal(LayoutInputAdapter(22, "full", ORDER)(x), x)


def test_training_dry_run_all_recipes(demo):
    from picsynth.__main__ import main

    root, _, manifest = demo
    for mode in ("full", "semantic", "pix2pix", "demo"):
        out = root / f"not_started_{mode}"
        main(
            [
                "train",
                "--recipe",
                str(ROOT / f"recipes/{mode}.yaml"),
                "--manifest",
                str(manifest),
                "--out",
                str(out),
            ]
        )
        assert not out.exists()


def test_composed_transform_matches_original_registration(demo):
    from picsynth.data.geometry_types import AcquisitionContract, Orientation
    from picsynth.data.raster import SimilarityFit, render_registered_occupancy
    from picsynth.data.geometry import orientation_matrix
    from picsynth.data.schema import ROLES

    _, path, _ = demo
    d = read_yaml(path)
    frame = merge(d["defaults"], d["frames"][0])
    compiled = compile_geometry(load_design(path.parent / "design.yaml"))
    orientation = Orientation(90, True, False)
    orient = orientation_matrix(compiled.bbox_um, orientation)
    theta = np.deg2rad(0.4)
    linear = np.array(
        [[np.cos(theta), -np.sin(theta)], [-np.sin(theta), -np.cos(theta)]]
    )
    route = np.array([12.5, -9.0])
    route_linear = np.array([[0.98, 0.01], [0.02, -1.02]])
    pivot = orient @ np.array([160.0, 160.0, 1.0])
    matrix = np.column_stack(
        (linear, np.array([160.0, 160.0]) - linear @ pivot[:2] + route_linear @ route)
    )
    fit = SimilarityFit(matrix, 1.0, 0.4, 0.0, route_linear)
    acquisition = AcquisitionContract(
        Path("."),
        "test",
        "demo",
        "paired",
        Path("."),
        None,
        (320, 320),
        None,
        frozenset(),
        frozenset(),
        None,
        None,
        orientation,
        "provided",
        {},
    )
    legacy, _ = render_registered_occupancy(
        compiled,
        acquisition,
        fit,
        tuple(route),
        (320, 320),
        physical_extent_um=frame["annotation"]["boundary_um"],
        channels=STORED,
        supersample=4,
        envelope_channels=frozenset({"grating"}),
        role_channels=ROLES,
    )
    combined = np.eye(3)
    combined[:2] = matrix
    combined = combined @ orient
    combined[:2, 2] -= route_linear @ route
    frame["transform_um_to_px"] = combined[:2].tolist()
    actual, _, _ = render_frame(compiled, frame)
    assert np.array_equal(actual, legacy)


def test_cached_dtype_and_scale_are_checked(demo, tmp_path):
    from picsynth.data.import_manifest import import_manifest

    _, _, original = demo
    simple = import_manifest(
        original, tmp_path / "local.yaml", ["frame_00", "frame_08"]
    )
    d = read_yaml(simple)
    src = Path(d["frames"][0]["occupancy"]["path"])
    layout, names = read_layout_npz(src)
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, layout=layout.astype(np.float32), channel_names=np.asarray(names))
    d["frames"][0]["occupancy"]["path"] = str(invalid)
    simple.write_text(yaml.safe_dump(d), encoding="utf-8")
    with pytest.raises(ValueError, match="uint8"):
        compile_dataset(simple, tmp_path / "out_float")
    np.savez(invalid, layout=layout, channel_names=np.asarray(names))
    d["frames"][0]["occupancy"]["value_scale"] = 1
    simple.write_text(yaml.safe_dump(d), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid cached occupancy"):
        compile_dataset(simple, tmp_path / "out_scale")
