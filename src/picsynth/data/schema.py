"""Two explicit input documents, without routes or acquisition registries."""

from __future__ import annotations
import copy
import re
from pathlib import Path
import numpy as np
import yaml
from picsynth.model.tensor import STORED

ROLES = {
    f"structure:{r}": "structure_outline"
    for r in ("outline", "outer_outline", "core_outline", "grating_outline")
}
FACETS = {"polished", "diced", "metal_damaged", "unknown", "unobserved"}


def read_yaml(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping: {path}")
    return data


def keys(data, allowed, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping")
    extra = set(data) - set(allowed)
    if extra:
        raise ValueError(f"{where}: unknown fields {sorted(extra)}")


def path_from(base, value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def finite(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite array of shape {shape}")
    return a


def polygon(value, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3 or (not np.isfinite(a).all()):
        raise ValueError(f"{name}: expected at least three finite 2D points")
    return a


def transform(value):
    a = finite(value, (2, 3), "transform_um_to_px")
    if abs(np.linalg.det(a[:, :2])) < 1e-12:
        raise ValueError("Singular transform_um_to_px")
    return a


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def load_design(path):
    from picsynth.data.geometry_types import DesignContract, LayerRule

    path = Path(path).resolve()
    d = read_yaml(path)
    keys(
        d,
        {"schema", "id", "layout", "top_cell", "layers", "ignored_cells", "cell_rules"},
        "design",
    )
    if d.get("schema") != "picsynth.generator_design.v1":
        raise ValueError("Unsupported design schema")
    source = path_from(path.parent, d["layout"])
    if source.suffix.lower() not in {".gds", ".gdsii", ".oas", ".oasis"}:
        raise ValueError("Layout must be GDSII or OASIS")

    def rule(key, item, cell=None):
        if not re.fullmatch("\\d+/\\d+", str(key)):
            raise ValueError(f"Invalid layer/datatype: {key}")
        keys(item, {"channels", "operation", "ignore"}, f"layer {key}")
        names = tuple(item.get("channels", []))
        if set(names) - set(STORED) or len(set(names)) != len(names):
            raise ValueError(f"Invalid channels: {names}")
        if "structure_outline" in names and "structure" in names:
            raise ValueError("Use separate core and outline layers/rules")
        operation = item.get("operation", "add")
        if operation not in {"add", "subtract"}:
            raise ValueError("operation must be add or subtract")
        ignored = item.get("ignore", False)
        if type(ignored) is not bool or (ignored and names):
            raise ValueError(
                "ignore must be boolean; ignored layers cannot emit channels"
            )
        return LayerRule(
            str(key),
            str(key),
            tuple(("structure" if n == "structure_outline" else n for n in names)),
            "outline" if "structure_outline" in names else "core",
            operation,
            ignored,
            cell,
        )

    rules = {str(k): rule(k, v) for k, v in d["layers"].items()}
    cell_rules = []
    for c in d.get("cell_rules", []):
        keys(c, {"cell", "layer", "channels", "operation", "ignore"}, "cell rule")
        cell_rules.append(
            rule(
                c["layer"],
                {k: v for k, v in c.items() if k not in {"cell", "layer"}},
                c["cell"],
            )
        )
    if len({(r.source_cell, r.key) for r in cell_rules}) != len(cell_rules):
        raise ValueError("Duplicate cell/layer rules")
    return DesignContract(
        path,
        str(d["id"]),
        source,
        "oas" if source.suffix.lower() in {".oas", ".oasis"} else "gds",
        str(d["top_cell"]),
        "um",
        rules,
        tuple(cell_rules),
        {},
        frozenset(d.get("ignored_cells", [])),
        {},
        "error",
        {},
    )


def project(points, matrix):
    return np.asarray(points, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]


def compile_geometry(contract):
    from picsynth.data.geometry import compile_design, read_layout_library

    lib = read_layout_library(contract)
    if not np.isclose(lib.unit, 1e-06, rtol=1e-10, atol=0):
        raise ValueError(
            "This rasterizer requires GDS/OAS user units of 1 micrometre; convert the layout first"
        )
    return compile_design(contract)


def render_frame(design, frame):
    """Rasterize named GDS layers using an already-known affine transform and physical annotations."""
    from picsynth.data.geometry_types import AcquisitionContract, Orientation
    from picsynth.data.raster import SimilarityFit, render_registered_occupancy

    matrix = transform(frame["transform_um_to_px"])
    width, height = frame["size_px"]
    annotation = frame.get("annotation", {})
    boundary = annotation.get("boundary_um", [])
    if boundary:
        polygon(boundary, "boundary_um")
    exclusions = annotation.get("exclusions_um", [])
    raw_exclusions, polygons = ([], {})
    for i, exclusion in enumerate(exclusions):
        keys(exclusion, {"polygon", "channels"}, "exclusion")
        polygon(exclusion["polygon"], "exclusion polygon")
        if set(exclusion["channels"]) - set(STORED):
            raise ValueError("Unknown exclusion channel")
        raw_exclusions.append(
            {"exception_id": str(i), "channels": exclusion["channels"]}
        )
        polygons[str(i)] = exclusion["polygon"]
    disabled = frame.get("disabled_channels", [])
    if set(disabled) - set(STORED):
        raise ValueError("Unknown disabled channel")
    for layer in frame.get("disabled_layers", []):
        if not re.fullmatch("\\d+/\\d+", str(layer)):
            raise ValueError("Invalid disabled layer")
    acquisition = AcquisitionContract(
        Path("."),
        frame["id"],
        design.contract.design_id,
        "paired",
        Path("."),
        None,
        (width, height),
        None,
        frozenset(frame.get("disabled_layers", [])),
        frozenset(disabled),
        None,
        None,
        Orientation(),
        "provided",
        {"geometry_exceptions": raw_exclusions},
    )
    ss = frame.get("supersample", 4)
    if type(ss) is not int or not 1 <= ss <= 16:
        raise ValueError("supersample must be an integer in [1,16]")
    fit = SimilarityFit(
        matrix, float(np.sqrt(abs(np.linalg.det(matrix[:, :2])))), 0.0, 0.0
    )
    layout, names = render_registered_occupancy(
        design,
        acquisition,
        fit,
        (0.0, 0.0),
        (height, width),
        physical_extent_um=boundary,
        geometry_exceptions=polygons,
        channels=STORED,
        supersample=ss,
        envelope_channels=frozenset({"grating"}),
        role_channels=ROLES,
        occlusion_policy=frame.get("occlusion_policy", "nominal"),
    )
    return (layout, names, 255 if ss > 1 else 1)


def projected_annotations(frame):
    """Project supplied boundary/coupler annotations; do not infer alignment or grating parameters."""
    annotation = frame.get("annotation", {})
    keys(
        annotation,
        {
            "boundary_um",
            "facet_types",
            "couplers_um",
            "exclusions_um",
            "facet_segments_px",
            "grating_couplers_px",
        },
        "annotation",
    )
    if "facet_segments_px" in annotation and (
        "boundary_um" in annotation or "facet_types" in annotation
    ):
        raise ValueError("Specify boundary/facets in um OR projected facet_segments_px")
    if "grating_couplers_px" in annotation and "couplers_um" in annotation:
        raise ValueError("Specify couplers in um OR projected grating_couplers_px")
    if annotation.get("facet_types") and (not annotation.get("boundary_um")):
        raise ValueError("facet_types requires boundary_um")
    segments = copy.deepcopy(annotation.get("facet_segments_px", []))
    couplers = copy.deepcopy(annotation.get("grating_couplers_px", []))
    if annotation.get("boundary_um") or annotation.get("couplers_um"):
        matrix = transform(frame["transform_um_to_px"])
        boundary = annotation.get("boundary_um", [])
        if boundary:
            pts = project(polygon(boundary, "boundary_um"), matrix)
            types = annotation.get("facet_types", ["unknown"] * len(pts))
            if len(types) != len(pts):
                raise ValueError("One facet type is required per boundary edge")
            segments = [
                {
                    "start": p.tolist(),
                    "end": pts[(i + 1) % len(pts)].tolist(),
                    "facet": types[i],
                }
                for i, p in enumerate(pts)
            ]
        for c in annotation.get("couplers_um", []):
            keys(c, {"centroid", "pitch_um", "angle_deg", "duty"}, "coupler")
            theta = np.deg2rad(float(c["angle_deg"]))
            direction = matrix[:, :2] @ np.array([np.cos(theta), np.sin(theta)])
            angle = np.arctan2(direction[1], direction[0])
            pitch = float(c["pitch_um"])
            if not np.isfinite(pitch) or pitch <= 0:
                raise ValueError("pitch_um must be positive")
            couplers.append(
                {
                    "centroid": project(
                        finite(c["centroid"], (2,), "centroid"), matrix
                    ).tolist(),
                    "pitch_norm": float(np.clip(pitch / 2.0, 0, 1)),
                    "dir_sin2t": float(np.sin(2 * angle)),
                    "dir_cos2t": float(np.cos(2 * angle)),
                    "duty": float(c["duty"]),
                }
            )
    for s in segments:
        keys(s, {"start", "end", "facet"}, "facet segment")
        finite(s["start"], (2,), "start")
        finite(s["end"], (2,), "end")
        if s["facet"] not in FACETS:
            raise ValueError(f"Unknown facet type: {s['facet']}")
    if segments:
        if len(segments) < 3 or any(
            (
                not np.allclose(
                    s["end"],
                    segments[(i + 1) % len(segments)]["start"],
                    rtol=0,
                    atol=1e-06,
                )
                for i, s in enumerate(segments)
            )
        ):
            raise ValueError("Facet segments must form an ordered closed polygon")
    for c in couplers:
        keys(
            c,
            {"centroid", "pitch_norm", "dir_sin2t", "dir_cos2t", "duty"},
            "projected coupler",
        )
        finite(c["centroid"], (2,), "centroid")
        for name, lo, hi in [
            ("pitch_norm", 0, 1),
            ("duty", 0, 1),
            ("dir_sin2t", -1, 1),
            ("dir_cos2t", -1, 1),
        ]:
            if not np.isfinite(c[name]) or not lo <= c[name] <= hi:
                raise ValueError(f"Invalid coupler {name}")
    return (segments, couplers)
