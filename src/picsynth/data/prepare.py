"""Compile dataset inputs into a training manifest."""

from pathlib import Path
import copy
import hashlib
import json
import tempfile
import re
import numpy as np
from PIL import Image
from picsynth.data.schema import (
    read_yaml,
    keys,
    path_from,
    finite,
    transform,
    merge,
    load_design,
    compile_geometry,
    render_frame,
    projected_annotations,
)
from picsynth.model.tensor import STORED, ORDER, NUMERIC
from picsynth.data.io import write_json
from picsynth.model.tensor import read_layout_npz, write_layout_npz


def _compile_dataset(dataset_path, output):
    path = Path(dataset_path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output must be new: {output}")
    dataset_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    d = read_yaml(path)
    keys(d, {"schema", "designs", "style_vocab", "defaults", "frames", "conditioning_policy"}, "dataset")
    if d.get("schema") != "picsynth.generator_dataset.v1":
        raise ValueError("Unsupported dataset schema")
    policy = d.get("conditioning_policy", "opaque_metal")
    if policy not in {"opaque_metal", "nominal"}:
        raise ValueError("Unknown conditioning policy")
    vocab = d["style_vocab"]
    keys(vocab, {"camera", "illumination", "color"}, "style_vocab")
    for name in ("camera", "illumination", "color"):
        v = vocab[name]
        if (
            not isinstance(v, list)
            or not v
            or any(not isinstance(x, str) or not x for x in v)
            or len(v) != len(set(v))
        ):
            raise ValueError(f"Invalid vocabulary: {name}")
    manifest = {
        "schema": "picsynth.prepared_dataset.v1",
        "conditioning_policy": policy,
        "source_fingerprints": {"dataset_sha256": dataset_sha256, "designs": {}},
        "channels": {"stored": list(STORED), "order": list(ORDER)},
        "style": {
            **{k + "_names": list(vocab[k]) for k in vocab},
            "numeric_features": list(NUMERIC),
        },
        "splits": {"train": [], "validation": [], "test": []},
        "frames": {},
    }
    designs = {}
    ids = set()
    images_by_split = {}
    inputs_by_split = {}
    if not d.get("frames"):
        raise ValueError("Dataset has no frames")
    # Identity and split checks run before any raster files are written.
    frames = [merge(d.get("defaults", {}), raw) for raw in d["frames"]]
    for frame_index, frame in enumerate(frames):
        keys(
            frame,
            {
                "id",
                "split",
                "image",
                "size_px",
                "design",
                "transform_um_to_px",
                "occupancy",
                "imaging",
                "annotation",
                "supersample",
                "disabled_layers",
                "disabled_channels",
                "occlusion_policy",
            },
            "frame",
        )
        stem = frame["id"]
        if (
            not isinstance(stem, str)
            or not re.fullmatch(r"[A-Za-z0-9_:.-]+", stem)
            or stem in ids
        ):
            raise ValueError(f"Invalid/duplicate frame id: {stem}")
        ids.add(stem)
        split = frame["split"]
        if split not in manifest["splits"]:
            raise ValueError(f"Unknown split: {split}")
        image = str(path_from(path.parent, frame["image"]))
        if image in images_by_split and images_by_split[image] != split:
            raise ValueError("The same image path occurs in different splits")
        images_by_split[image] = split
        if "occupancy" in frame:
            identity = (
                "cache",
                str(path_from(path.parent, frame["occupancy"]["path"])),
            )
        else:
            matrix = transform(frame["transform_um_to_px"])
            identity = (
                "geometry",
                frame["design"],
                tuple(frame["size_px"]),
                tuple(matrix.flat),
            )
        if identity in inputs_by_split and inputs_by_split[identity] != split:
            raise ValueError("The same layout frame occurs in different splits")
        inputs_by_split[identity] = split
    for frame_index, frame in enumerate(frames):
        stem, split = frame["id"], frame["split"]
        size = frame["size_px"]
        if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("size_px must be [positive integer width, height]")
        width, height = size
        image_path = path_from(path.parent, frame["image"])
        with Image.open(image_path) as image:
            if image.size != (width, height):
                raise ValueError(f"Image dimensions differ for {stem}")
        segments, couplers = projected_annotations(frame)
        imaging = frame["imaging"]
        keys(
            imaging,
            {"camera", "illumination", "color", "numeric", "background_rgb"},
            "imaging",
        )
        labels = {name + "_id": vocab[name].index(imaging[name]) for name in vocab}
        numeric_map = copy.deepcopy(imaging.get("numeric", {}))
        keys(numeric_map, NUMERIC, "numeric")
        if "occupancy" in frame:
            if any(
                k in frame
                for k in ("supersample", "disabled_layers", "disabled_channels", "occlusion_policy")
            ) or any(
                k in frame.get("annotation", {})
                for k in ("boundary_um", "exclusions_um")
            ):
                raise ValueError(
                    "Cached occupancy cannot be combined with raster/clipping instructions; use projected annotations"
                )
            keys(frame["occupancy"], {"path", "value_scale"}, "occupancy")
            layout_path = path_from(path.parent, frame["occupancy"]["path"])
            scale = frame["occupancy"]["value_scale"]
            if scale not in (1, 255):
                raise ValueError("value_scale must be 1 or 255")
            with np.load(layout_path, allow_pickle=False) as cache:
                if cache["layout"].dtype != np.uint8:
                    raise ValueError(
                        "Cached layout must be uint8; implicit conversion is forbidden"
                    )
            layout, names = read_layout_npz(layout_path)
            if (
                set(names) != set(STORED)
                or len(names) != len(STORED)
                or layout.shape[1:] != (height, width)
                or layout.max() > scale
            ):
                raise ValueError(f"Invalid cached occupancy: {stem}")
        else:
            design_id = frame["design"]
            if design_id not in designs:
                contract = load_design(path_from(path.parent, d["designs"][design_id]))
                if contract.design_id != design_id:
                    raise ValueError("Design reference/id mismatch")
                manifest["source_fingerprints"]["designs"][design_id] = {
                    "definition_sha256": hashlib.sha256(contract.path.read_bytes()).hexdigest(),
                    "layout_sha256": hashlib.sha256(contract.source_path.read_bytes()).hexdigest(),
                }
                designs[design_id] = compile_geometry(contract)
            layout, names, scale = render_frame(designs[design_id], frame)
            layout_path = output / "layouts" / f"{frame_index:06d}.npz"
            write_layout_npz(layout_path, layout, names)
        bg = imaging.get("background_rgb")
        if bg is not None:
            if set(numeric_map) & {"background_r", "background_g", "background_b"}:
                raise ValueError(
                    "Specify background_rgb OR numeric background components"
                )
            if isinstance(bg, str) and bg == "measure":
                from picsynth.data.background import measure_background_rgb

                background = measure_background_rgb(image_path, layout_path, STORED)
            else:
                background = finite(bg, (3,), "background_rgb")
                if (np.abs(background) > 1).any():
                    raise ValueError("background_rgb must be normalized to [-1,1]")
            numeric_map.update(
                {f"background_{c}": float(v) for c, v in zip("rgb", background)}
            )
        numeric, valid = [], []
        for name in NUMERIC:
            if name not in numeric_map:
                raise ValueError(f"Explicit numeric value or null required: {name}")
            item = numeric_map[name]
            if isinstance(item, dict):
                keys(item, {"value", "valid"}, name)
                value, flag = float(item["value"]), float(item["valid"])
            else:
                value, flag = (0.0, 0.0) if item is None else (float(item), 1.0)
            if not np.isfinite([value, flag]).all() or flag not in (0.0, 1.0):
                raise ValueError(f"Invalid numeric feature: {name}")
            numeric.append(value)
            valid.append(flag)
        manifest["frames"][stem] = {
            "layout_file": str(layout_path),
            "real_image": str(image_path),
            "width": width,
            "height": height,
            "value_scale": scale,
            "occlusion_policy": frame.get("occlusion_policy", "nominal") if "occupancy" not in frame else "external_cache_unspecified",
            **labels,
            "numeric": numeric,
            "numeric_valid": valid,
            "facet_segments_px": segments,
            "grating_couplers_px": couplers,
        }
        manifest["splits"][split].append(stem)
    if not manifest["splits"]["train"] or not manifest["splits"]["validation"]:
        raise ValueError("Explicit nonempty train and validation splits required")
    write_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def compile_dataset(dataset_path, output):
    """Commit a fully validated runtime dataset, leaving no partial output on failure."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output must be new: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".picsynth-prepare-", dir=output.parent
    ) as temporary:
        stage = Path(temporary) / "prepared"
        manifest_path = _compile_dataset(dataset_path, stage)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        for frame in data["frames"].values():
            layout_path = Path(frame["layout_file"])
            if layout_path.is_relative_to(stage):
                frame["layout_file"] = str(output / layout_path.relative_to(stage))
        write_json(manifest_path, data)
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return output / "manifest.json"
