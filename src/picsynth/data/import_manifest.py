"""Local-only migration of a small existing paired subset, without copying photos."""

import json
from pathlib import Path
import yaml
from picsynth.data.schema import path_from
from picsynth.model.tensor import NUMERIC, STORED, ORDER


def import_manifest(manifest_path, out, ids):
    source = Path(manifest_path).resolve()
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    d = json.loads(source.read_text(encoding="utf-8"))
    if d.get("schema") != "picsynth.prepared_dataset.v1":
        raise ValueError("Expected a prepared training manifest")
    if (
        tuple(d["channels"]["stored"]) != STORED
        or tuple(d["channels"]["order"]) != ORDER
        or tuple(d["style"]["numeric_features"]) != NUMERIC
    ):
        raise ValueError(
            "Only the published 22-channel/six-numeric-feature contract is supported"
        )
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate requested frame IDs")
    vocab = {k: d["style"][k + "_names"] for k in ("camera", "illumination", "color")}
    frames = []
    for stem in ids:
        f = d["frames"][stem]
        splits = [
            s for s in ("train", "validation", "test") if stem in d["splits"].get(s, [])
        ]
        if len(splits) != 1:
            raise ValueError(f"Frame must belong to exactly one split: {stem}")
        numeric, valid = f["numeric"], f["numeric_valid"]
        if len(numeric) != len(NUMERIC) or len(valid) != len(NUMERIC):
            raise ValueError("Numeric feature count differs")
        frames.append(
            {
                "id": stem,
                "split": splits[0],
                "image": str(path_from(source.parent, f["real_image"])),
                "size_px": [f["width"], f["height"]],
                "occupancy": {
                    "path": str(path_from(source.parent, f["layout_file"])),
                    "value_scale": f.get("value_scale", 1),
                },
                "imaging": {
                    **{k: vocab[k][f[k + "_id"]] for k in vocab},
                    "numeric": {
                        k: {"value": v, "valid": flag}
                        for k, v, flag in zip(NUMERIC, numeric, valid)
                    },
                },
                "annotation": {
                    "facet_segments_px": f.get("facet_segments_px", []),
                    "grating_couplers_px": f.get("grating_couplers_px", []),
                },
            }
        )
    result = {
        "schema": "picsynth.generator_dataset.v1",
        "conditioning_policy": d.get("conditioning_policy", "opaque_metal"),
        "style_vocab": vocab,
        "frames": frames,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(result, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return out
