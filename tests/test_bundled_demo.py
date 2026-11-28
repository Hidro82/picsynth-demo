"""Demo geometry, photographs and dataset splits."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import gdstk
import numpy as np
from PIL import Image
import yaml

DEMO = Path(__file__).resolve().parents[1] / "examples/demo"


def test_gds_contains_only_active_geometry():
    design = yaml.safe_load((DEMO / "design.yaml").read_text(encoding="utf-8"))
    expected = {
        tuple(map(int, k.split("/")))
        for k, v in design["layers"].items()
        if v.get("channels") and not v.get("ignore", False)
    }
    assert len(expected) == 7
    path = DEMO / design["layout"]
    library = gdstk.read_gds(str(path))
    assert library.name == "DEMO" and not library.properties
    assert len(library.cells) == 1
    cell = library.cells[0]
    assert cell.name == design["top_cell"] == "DEMO"
    assert not (cell.properties or cell.references or cell.paths or cell.labels)
    assert {(p.layer, p.datatype) for p in cell.polygons} == expected
    assert len(cell.polygons) == 9557
    for poly in cell.polygons:
        assert not poly.properties
        assert np.min(poly.points) >= 0 and np.max(poly.points) <= 5000
    checks = json.loads((DEMO / "CHECKS.json").read_text(encoding="utf-8"))
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == checks["geometry"]["extracted_sha256"]
    )
    gratings = [p for p in cell.polygons if p.layer == 1]
    assert len(gratings) == 46
    for p in gratings:
        bounds = np.array(p.bounding_box())
        assert len(p.points) == 4 and np.all(bounds[1] - bounds[0] > 10)
        assert np.isclose(p.area(), np.prod(bounds[1] - bounds[0]))
    others = [p for p in cell.polygons if p.layer != 1]
    records = sorted((p.layer, p.datatype, tuple(map(tuple, np.rint(p.points * 1000).astype(int).tolist()))) for p in others)
    digest = hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
    assert digest == checks["geometry"]["non_grating_geometry_sha256"]
    preview = ET.parse(DEMO/"previews/layout.svg")
    rectangles = [p for p in preview.getroot().iter("{http://www.w3.org/2000/svg}polygon") if p.attrib.get("data-layer") == "1/1000"]
    assert len(rectangles) == len(gratings)
    actual = {tuple(map(tuple, np.rint(p.points*1000).astype(int).tolist())) for p in gratings}
    drawn = {tuple(tuple(int(round(float(x)*1000)) for x in point.split(",")) for point in p.attrib["points"].split()) for p in rectangles}
    assert drawn == actual


def test_raw_gds_has_no_optional_metadata():
    data = (DEMO / "demo.gds").read_bytes()
    allowed = {
        0x00,
        0x01,
        0x02,
        0x03,
        0x04,
        0x05,
        0x06,
        0x07,
        0x08,
        0x0D,
        0x0E,
        0x10,
        0x11,
    }
    offset = 0
    strings = []
    while offset < len(data):
        length, kind, dtype = struct.unpack_from(">HBB", data, offset)
        assert length >= 4 and length % 2 == 0 and offset + length <= len(data)
        assert kind in allowed
        payload = data[offset + 4 : offset + length]
        if dtype == 6:
            strings.append(payload.rstrip(b"\0").decode("ascii"))
        if kind in {0x01, 0x05}:
            assert (
                struct.unpack(">12h", payload) == (100, 1, 1, 0, 0, 0) * 2
            )  # gdstk encodes year since 1900
        offset += length
    assert offset == len(data)
    assert strings == ["DEMO", "DEMO"]


def test_demo_paths_splits_and_original_photos():
    data = yaml.safe_load((DEMO / "dataset.yaml").read_text(encoding="utf-8"))
    checks = json.loads((DEMO / "CHECKS.json").read_text(encoding="utf-8"))
    photos = {p["id"]: p for p in checks["photos"]}
    assert len(data["frames"]) == len(photos) == 432
    assert Counter(f["split"] for f in data["frames"]) == {"train": 360, "validation": 72}
    assert Counter(p["illumination"] for p in photos.values()) == {"normal":144,"light":144,"dark":144}
    assert Counter(p["orientation_deg"] for p in photos.values()) == {0:108,90:108,180:108,270:108}
    assert len({p["image_sha256"] for p in photos.values()}) == 432
    for rel in [*data["designs"].values(), *(f["image"] for f in data["frames"])]:
        assert not Path(rel).is_absolute()
        path = (DEMO / rel).resolve()
        assert path.is_relative_to(DEMO.resolve()) and path.is_file()
    for frame in data["frames"]:
        photo = photos[frame["id"]]
        path = DEMO / frame["image"]
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == photo["image_sha256"]
        )
        assert frame["split"] == photo["split"]
        with Image.open(path) as im:
            assert im.size == (2560, 2560) and not im.getexif()
            assert set(im.info) <= {
                "jfif",
                "jfif_version",
                "jfif_unit",
                "jfif_density",
                "dpi",
            }
        assert np.asarray(frame["transform_um_to_px"]).shape == (2, 3)


def test_repeated_lighting_views_stay_in_one_split():
    data = yaml.safe_load((DEMO/"dataset.yaml").read_text(encoding="utf-8"))
    frames = {f["id"]:f for f in data["frames"]}
    groups = json.loads((DEMO/"GROUPS.json").read_text(encoding="utf-8"))["groups"]
    assert len(groups) == 144
    assert set(frames) == {i for g in groups.values() for i in g["ids"]}
    for group in groups.values():
        members = [frames[i] for i in group["ids"]]
        assert len(members) == 3
        assert {f["split"] for f in members} == {group["split"]}
        assert {f["imaging"]["illumination"] for f in members} == {"normal","light","dark"}
        assert all(np.allclose(f["transform_um_to_px"], members[0]["transform_um_to_px"],atol=1e-9,rtol=0) for f in members)
        assert all(f["imaging"]["numeric"]["metal_present"]["value"] == 0 for f in members)


def test_published_datasets_omit_physical_grating_parameters():
    from picsynth.data.schema import merge, projected_annotations
    from picsynth.model.features import render_grating_param_channels

    checks = json.loads((DEMO/"CHECKS.json").read_text(encoding="utf-8"))
    for name, hash_key in (("dataset.yaml", "dataset_sha256"), ("dataset_tiny.yaml", "dataset_tiny_sha256")):
        raw = (DEMO/name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == checks[hash_key]
        data = yaml.safe_load(raw)
        for source in data["frames"]:
            frame = merge(data.get("defaults", {}), source)
            assert not {"grating_couplers_px", "couplers_um"} & set(frame.get("annotation", {}))
            _, couplers = projected_annotations(frame)
            assert couplers == []
    channels = render_grating_param_channels((16, 16), (0, 0, 16, 16), np.ones((16, 16), np.uint8), [])
    assert len(channels) == 4 and all(not np.any(c) for c in channels.values())
