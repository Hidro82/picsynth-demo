"""Generate tiny procedural fixtures, not microscope photos or neural predictions."""

import argparse
from pathlib import Path
import shutil
import gdstk
import numpy as np
from PIL import Image
from picsynth.data.schema import (
    load_design,
    compile_geometry,
    render_frame,
    merge,
    read_yaml,
)


def build(out):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    for name in ("design.yaml", "dataset.yaml"):
        shutil.copyfile(source / name, out / name)
    library = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = library.new_cell("DEMO")
    for i in range(10):
        x = 400 * i
        # Layer numbers are illustrative; the descriptor assigns their meaning.
        for layer, box in [
            (1, ((25, 60), (270, 65))),
            (2, ((20, 52), (278, 74))),
            (3, ((245, 55), (280, 85))),
            (4, ((45, 125), (100, 180))),
            (5, ((120, 210), (150, 240))),
            (6, ((190, 220), (210, 240))),
            (7, ((210, 130), (245, 165))),
            (8, ((30, 240), (60, 265))),
        ]:
            (a, b), (c, d) = box
            cell.add(gdstk.rectangle((x + a, b), (x + c, d), layer=layer))
        # Different core path per frame; no reference to any existing chip.
        cell.add(gdstk.rectangle((x + 80, 65), (x + 85, 95 + i * 4), layer=1))
    library.write_gds(str(out / "demo.gds"))
    design = compile_geometry(load_design(out / "design.yaml"))
    doc = read_yaml(out / "dataset.yaml")
    (out / "images").mkdir()
    colors = np.array(
        [
            [40, 60, 20],
            [75, -35, 55],
            [60, 30, 20],
            [-65, -50, 55],
            [25, 10, -40],
            [-70, -15, 55],
            [-30, 15, -20],
            [80, 65, 40],
        ],
        dtype=np.float32,
    )
    for i, raw in enumerate(doc["frames"]):
        frame = merge(doc["defaults"], raw)
        layout, _, scale = render_frame(design, frame)
        rng = np.random.default_rng(100 + i)
        rgb = np.full((320, 320, 3), [165, 175, 100], dtype=np.float32)
        rgb += np.einsum("chw,cd->hwd", layout.astype(np.float32) / scale, colors)
        rgb += rng.normal(0, 1.5, rgb.shape).astype(np.float32)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(
            out / frame["image"]
        )
    print(out / "dataset.yaml")
    return out / "dataset.yaml"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    build(p.parse_args().out)
