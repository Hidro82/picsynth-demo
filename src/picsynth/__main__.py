"""Minimal command-line interface; training commands are printed by default."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from picsynth.data.schema import read_yaml, keys
from picsynth.model.input_modes import RESEARCH_MODES


def training_command(args):
    recipe = read_yaml(args.recipe)
    keys(recipe, {"schema", "architecture", "training"}, "recipe")
    if recipe.get("schema") != "picsynth.generator_recipe.v1":
        raise ValueError("Unsupported recipe schema")
    architecture = recipe["architecture"]
    if architecture not in (*RESEARCH_MODES, "pix2pix"):
        raise ValueError("Unknown architecture")
    override = getattr(args, "layout_input_mode", None)
    if override is not None:
        if architecture == "pix2pix":
            raise ValueError("Layout input ablations apply to the SPADE model, not pix2pix")
        if override not in RESEARCH_MODES:
            raise ValueError("Unknown layout input mode")
        architecture = override
    options = dict(recipe["training"])
    if set(options) & {"manifest", "out", "resume", "init_generator", "layout_input_mode"}:
        raise ValueError(
            "Dataset, output, checkpoints and input-mode overrides must be explicit CLI arguments"
        )
    options.update(
        manifest=str(Path(args.manifest).resolve()), out=str(Path(args.out).resolve())
    )
    for name in ("seed", "device", "workers", "batch", "epochs"):
        if getattr(args, name) is not None:
            options[name] = getattr(args, name)
    if architecture == "pix2pix":
        if options.get("device") == "auto":
            raise ValueError("pix2pix device must be explicit: cuda or cpu")
        module = "picsynth.baseline.training"
        if args.resume:
            options["resume"] = True
    else:
        module = "picsynth.model.training"
        options["layout_input_mode"] = architecture
        if args.resume:
            options["resume"] = str(Path(args.out).resolve() / "checkpoints/latest.pt")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    # Fail before a long run: published recipes require valid crop sizes and enough frames.
    batch = int(options.get("batch", 16))
    patches = int(options.get("patches_per_frame", 4))
    frames_per_batch = (
        max(1, batch // 4)
        if architecture == "pix2pix"
        else min(
            batch, max(int(options.get("frames_per_batch", 8)), -(-batch // patches))
        )
    )
    if (
        min(batch, patches, int(options.get("epochs", 30))) < 1
        or int(options.get("workers", 0)) < 0
    ):
        raise ValueError("Batch, patches, epochs must be positive; workers nonnegative")
    if (
        frames_per_batch * patches < batch
        or len(manifest["splits"]["train"]) < frames_per_batch
    ):
        raise ValueError(
            f"Recipe needs at least {frames_per_batch} training frames and a fillable batch"
        )
    if not manifest["splits"].get("validation"):
        raise ValueError("Validation split is empty")
    crop = int(options.get("crop_size", 256))
    for split in ("train", "validation"):
        for stem in manifest["splits"][split]:
            f = manifest["frames"][stem]
            if min(f["width"], f["height"]) < crop:
                raise ValueError(f"Frame {stem} is smaller than crop_size")
    command = [sys.executable, "-u", "-m", module]
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                command.append(flag)
            elif name in {"amp", "deterministic", "condition_spade_on_style"}:
                command.append("--no-" + name.replace("_", "-"))
        else:
            command.extend([flag, str(value)])
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "prepare", help="Rasterize/validate inputs and write training manifest"
    )
    p.add_argument("dataset")
    p.add_argument("--out", required=True)
    p = sub.add_parser(
        "import-manifest",
        help="Reuse selected images and occupancy caches from a prepared manifest",
    )
    p.add_argument("manifest")
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser(
        "train", help="Print training command; --execute explicitly starts training"
    )
    p.add_argument("--recipe", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layout-input-mode", choices=RESEARCH_MODES)
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    p.add_argument("--workers", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true")
    p = sub.add_parser("ablations", help="Print a frozen input-ablation queue; --execute starts training")
    p.add_argument("--suite", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--device")
    p.add_argument("--workers", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        from picsynth.data.prepare import compile_dataset

        print(compile_dataset(args.dataset, args.out))
    elif args.command == "import-manifest":
        from picsynth.data.import_manifest import import_manifest

        print(import_manifest(args.manifest, args.out, args.ids))
    elif args.command == "ablations":
        from picsynth.ablations import run_suite
        run_suite(args)
    else:
        command = training_command(args)
        print(
            subprocess.list2cmdline(command)
            if os.name == "nt"
            else shlex.join(command),
            flush=True,
        )
        if args.execute:
            out = Path(args.out)
            if out.exists() and any(out.iterdir()) and not args.resume:
                raise ValueError("Nonempty run directory: use a new output or --resume")
            if args.resume:
                recipe = read_yaml(args.recipe)
                checkpoint = out / (
                    "latest.pt"
                    if recipe["architecture"] == "pix2pix"
                    else "checkpoints/latest.pt"
                )
                if not checkpoint.is_file():
                    raise FileNotFoundError(checkpoint)
            subprocess.run(command, check=True)
        else:
            print("Dry run. Add --execute to start training.")


if __name__ == "__main__":
    main()
