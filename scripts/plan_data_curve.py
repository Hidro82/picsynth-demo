"""Prepare nested demo subsets and equal-update training commands."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import os

import yaml

from picsynth.__main__ import training_command

ROOT = Path(__file__).resolve().parents[1]


def nested_ids(groups, count):
    """Keep lighting triplets intact and balance all four acquisition angles."""
    if count not in (24, 48, 96, 192, 360):
        raise ValueError("Unsupported training subset size")
    result = []
    for angle in (0, 90, 180, 270):
        pool = sorted(k for k,g in groups.items() if g["angle_deg"] == angle and g["split"] == "train")
        selected = [min(pool, key=lambda k: (sum((x-2500)**2 for x in groups[k]["center_local_um"]), k))]
        while len(selected) < count//12:
            candidates = [k for k in pool if k not in selected]
            chosen = max(candidates, key=lambda k: (
                min(sum((a-b)**2 for a,b in zip(groups[k]["center_local_um"],groups[s]["center_local_um"])) for s in selected), k))
            selected.append(chosen)
        for key in selected:
            result.extend(sorted(groups[key]["ids"]))
    assert len(result) == count and len(set(result)) == count
    return result


def prepare(manifest_path, out, seeds, steps, device):
    if out.exists():
        raise FileExistsError(out)
    if steps < 1 or not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Positive step budget and distinct nonnegative seeds required")
    metadata = json.loads((ROOT/"examples/demo/GROUPS.json").read_text(encoding="utf-8"))
    full = json.loads(manifest_path.read_text(encoding="utf-8"))
    demo = ROOT / "examples/demo"
    fingerprints = {
        "dataset_sha256": hashlib.sha256((demo / "dataset.yaml").read_bytes()).hexdigest(),
        "designs": {"demo": {
            "definition_sha256": hashlib.sha256((demo / "design.yaml").read_bytes()).hexdigest(),
            "layout_sha256": hashlib.sha256((demo / "demo.gds").read_bytes()).hexdigest(),
        }},
    }
    if full.get("source_fingerprints") != fingerprints:
        raise ValueError("Prepared source fingerprints are missing or stale; prepare the current examples/demo/dataset.yaml into a new directory")
    expected = {i for g in metadata["groups"].values() for i in g["ids"]}
    if set(full["frames"]) != expected or set(full["splits"]["validation"]) != set(metadata["validation_ids"]):
        raise ValueError("Prepare the current expanded examples/demo/dataset.yaml first")
    if any(f.get("grating_couplers_px") for f in full["frames"].values()):
        raise ValueError("The current demo must omit physical grating annotations; regenerate prepared inputs")
    for f in full["frames"].values():
        for key in ("real_image", "layout_file"):
            path = Path(f[key])
            if not path.is_absolute(): f[key] = str((manifest_path.parent/path).resolve())
    base = yaml.safe_load((ROOT/"recipes/demo.yaml").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    jobs=[]; commands=[]
    for n in metadata["subset_train_counts"]:
        train = nested_ids(metadata["groups"], n)
        subset = copy.deepcopy(full)
        subset["splits"] = dict(train=train, validation=metadata["validation_ids"], test=[])
        subset["frames"] = {i:full["frames"][i] for i in train+metadata["validation_ids"]}
        mp = out/f"manifest_n{n:03d}.json"
        mp.write_text(json.dumps(subset,indent=2)+"\n",encoding="utf-8",newline="\n")
        recipe = copy.deepcopy(base)
        # Four patches per frame, batch four, two frames per group: n steps/epoch.
        validation_batches = math.ceil(len(metadata["validation_ids"]) * 2 / 4)
        recipe["training"].update(batch=4, patches_per_frame=4, frames_per_batch=2,
                                   epochs=math.ceil(steps/n), max_steps=steps,
                                   validation_batches=validation_batches, validation_crops_per_frame=2)
        rp = out/f"recipe_n{n:03d}.yaml"
        rp.write_text(yaml.safe_dump(recipe,sort_keys=False),encoding="utf-8",newline="\n")
        for seed in seeds:
            run = out/f"n{n:03d}_seed{seed}"
            args = argparse.Namespace(recipe=str(rp), manifest=str(mp), out=str(run), seed=seed,
                                      device=device, workers=None, batch=None, epochs=None,
                                      resume=False, layout_input_mode=None)
            command = training_command(args)
            commands.append(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command))
            jobs.append(dict(training_frames=n, seed=seed, max_steps=steps, out=str(run), command=command))
    plan = dict(schema="picsynth.data_curve.v1", jobs=jobs, validation_frames=72,
                comparison="Final step at equal optimizer-update budget; identical fixed validation crops; one specimen, overlapping fields of view.",
                saturation_measured=False)
    (out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8",newline="\n")
    (out/"commands.txt").write_text("\n\n".join(commands)+"\n",encoding="utf-8",newline="\n")
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[0,7,42])
    p.add_argument("--steps",type=int,default=10800)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    plan=prepare(a.manifest.resolve(),a.out.resolve(),a.seeds,a.steps,a.device)
    print(f"Prepared {len(plan['jobs'])} commands in {a.out}; no training launched.")


if __name__ == "__main__":
    main()
