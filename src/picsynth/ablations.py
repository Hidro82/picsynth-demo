"""Frozen queues for generator input ablations. Dry runs never train or write files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

from picsynth.data.schema import keys, read_yaml
from picsynth.model.input_modes import RESEARCH_MODES
from picsynth.model.tensor import ORDER


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_plan(args):
    from picsynth.__main__ import training_command
    from picsynth.model.training import build_parser

    suite_path = Path(args.suite).resolve()
    suite = read_yaml(suite_path)
    keys(suite, {"schema", "base_recipe", "modes", "seeds"}, "ablation suite")
    if suite.get("schema") != "picsynth.ablation_suite.v1":
        raise ValueError("Unsupported ablation suite schema")
    modes = suite["modes"]
    seeds = args.seeds if args.seeds is not None else suite["seeds"]
    if (not isinstance(modes, list) or not modes or len(set(modes)) != len(modes)
            or set(modes) - set(RESEARCH_MODES)):
        raise ValueError("Suite requires distinct supported input modes")
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Seeds must be distinct nonnegative integers")
    recipe_path = (suite_path.parent / suite["base_recipe"]).resolve()
    recipe = read_yaml(recipe_path)
    if recipe["architecture"] not in RESEARCH_MODES:
        raise ValueError("Input suites require a SPADE base recipe")
    manifest_path = Path(args.manifest).resolve()
    manifest = read_json(manifest_path)
    if manifest["channels"]["order"] != list(ORDER):
        raise ValueError("Ablation suites require the canonical named 22-channel order")
    output = Path(args.out).resolve()
    jobs = []
    for mode in modes:
        for seed in seeds:
            target = output / f"{mode}_seed{seed}"
            options = argparse.Namespace(
                recipe=str(recipe_path), manifest=str(manifest_path), out=str(target),
                layout_input_mode=mode, seed=seed, device=args.device, workers=args.workers,
                batch=args.batch, epochs=args.epochs, resume=False,
            )
            command = training_command(options)
            training = vars(build_parser().parse_args(command[4:]))
            if (training["max_steps"] != 0 or training["loss_mode"] != "perceptual"
                    or training["spade_layout_mode"] != "input"):
                raise ValueError("Published suites use complete Stage A epochs, perceptual loss and input SPADE")
            jobs.append({"mode": mode, "seed": seed, "out": str(target),
                         "command": command, "training": training})
    source = Path(__file__).resolve().parent
    plan = {
        "schema": "picsynth.ablation_plan.v1", "modes": modes, "seeds": seeds,
        "suite_sha256": sha(suite_path), "base_recipe_sha256": sha(recipe_path),
        "manifest_sha256": sha(manifest_path), "channels": list(ORDER),
        "implementation_sha256": {p.relative_to(source).as_posix(): sha(p)
                                   for p in sorted(source.rglob("*.py"))},
        "training": [j["training"] for j in jobs],
        "scope": "Generator input ablations at fixed capacity",
    }
    return plan, jobs


def run_state(job, plan):
    """Read trusted local run artifacts on CPU, without constructing a model."""
    output = Path(job["out"])
    if not output.exists() or not any(output.iterdir()):
        return "new"
    config_path = output / "train_config.json"
    latest = output / "checkpoints/latest.pt"
    if not config_path.is_file() or not latest.is_file():
        raise ValueError(f"Incomplete run without config/latest checkpoint: {output}; inspect it or use a new output root")
    config = read_json(config_path)
    previous = dict(config["training"])
    expected = dict(job["training"])
    for values in (previous, expected):
        values.pop("resume", None)
    if previous != expected or config["manifest_sha256"] != plan["manifest_sha256"]:
        raise ValueError(f"Stored training recipe or manifest differs: {output}")
    if config["model"].get("layout_input_mode", "full") != job["mode"]:
        raise ValueError(f"Stored input mode differs: {output}")
    import torch

    checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
    if (checkpoint["model_config"] != config["model"]
            or checkpoint["manifest_sha256"] != plan["manifest_sha256"]
            or list(checkpoint["channel_names"]) != plan["channels"]):
        raise ValueError(f"Checkpoint provenance differs: {output}")
    epoch = int(checkpoint["epoch"])
    del checkpoint
    with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
    if epoch < 1 or epoch > expected["epochs"] or epochs != list(range(1, epoch + 1)):
        raise ValueError(f"Checkpoint epoch and metric history disagree: {output}; inspect artifacts before resuming")
    if epoch == expected["epochs"]:
        if not (output / "checkpoints/best.pt").is_file():
            raise ValueError(f"Completed run has no best checkpoint: {output}")
        return "complete"
    return "resume"


def run_suite(args):
    plan, jobs = build_plan(args)
    output = Path(args.out).resolve()
    frozen = output / "ablation_plan.json"
    if frozen.exists():
        if read_json(frozen) != plan:
            raise ValueError("Frozen ablation plan changed (recipe/data/seeds/code/output); use a new output root")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty output root has no frozen ablation plan; use a new output root")
    # Check the entire queue before starting any training.
    states = [run_state(job, plan) for job in jobs]
    if args.execute and not args.resume and "resume" in states:
        raise ValueError("Interrupted runs exist; add --resume or use a new output root")
    print(f"Input ablations: {len(jobs)} runs; only --execute can start training.")
    for job, state in zip(jobs, states):
        command = list(job["command"])
        if state == "resume":
            command += ["--resume", str(Path(job["out"]) / "checkpoints/latest.pt")]
        print(f"[{state}] {job['mode']} / seed {job['seed']}")
        if state != "complete":
            print(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command), flush=True)
    if not args.execute:
        print("Dry run: no training, output directories or plan files created.")
        return
    output.mkdir(parents=True, exist_ok=True)
    if not frozen.exists():
        temporary = frozen.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        temporary.replace(frozen)
    for job, state in zip(jobs, states):
        if state == "complete":
            continue
        command = list(job["command"])
        if state == "resume":
            command += ["--resume", str(Path(job["out"]) / "checkpoints/latest.pt")]
        subprocess.run(command, check=True)
        if run_state(job, plan) != "complete":
            raise RuntimeError(f"Training returned before the final epoch: {job['out']}")
    print("Ablation queue complete. Check each run's metrics.csv, previews/ and checkpoints/.")
