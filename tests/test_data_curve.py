"""Learning-curve subsets preserve acquisition groups and fixed evaluation data."""
import importlib.util
import hashlib
import json
from pathlib import Path

import pytest

from picsynth.model.training import build_parser

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("curve", ROOT/"scripts/plan_data_curve.py")
curve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curve)


def test_nested_subsets_keep_lighting_groups_and_validation_fixed():
    meta = json.loads((ROOT/"examples/demo/GROUPS.json").read_text(encoding="utf-8"))
    previous = set()
    for count in meta["subset_train_counts"]:
        ids = set(curve.nested_ids(meta["groups"],count))
        assert len(ids) == count and previous <= ids
        assert not ids & set(meta["validation_ids"])
        for group in meta["groups"].values():
            assert len(ids & set(group["ids"])) in (0,3)
        for angle in (0,90,180,270):
            angle_ids = {i for g in meta["groups"].values() if g["angle_deg"]==angle for i in g["ids"]}
            assert len(ids & angle_ids) == count//4
        previous = ids


def prepared_demo_manifest():
    meta = json.loads((ROOT/"examples/demo/GROUPS.json").read_text(encoding="utf-8"))
    ids = [i for g in meta["groups"].values() for i in g["ids"]]
    full = dict(frames={i:dict(real_image=f"images/{i}.jpg",layout_file=f"layouts/{i}.npz",width=2560,height=2560,grating_couplers_px=[]) for i in ids},
                splits=dict(train=[i for i in ids if i not in meta["validation_ids"]],validation=meta["validation_ids"],test=[]))
    demo = ROOT / "examples/demo"
    full["source_fingerprints"] = {
        "dataset_sha256": hashlib.sha256((demo / "dataset.yaml").read_bytes()).hexdigest(),
        "designs": {"demo": {
            "definition_sha256": hashlib.sha256((demo / "design.yaml").read_bytes()).hexdigest(),
            "layout_sha256": hashlib.sha256((demo / "demo.gds").read_bytes()).hexdigest(),
        }},
    }
    return meta, full


def test_plan_has_equal_updates_without_creating_training_runs(tmp_path):
    meta, full = prepared_demo_manifest()
    path=tmp_path/"manifest.json"; path.write_text(json.dumps(full),encoding="utf-8")
    out=tmp_path/"plan"; plan=curve.prepare(path,out,[0,7],10800,"cpu")
    assert len(plan["jobs"]) == 10
    for job in plan["jobs"]:
        assert job["max_steps"] == 10800 and not Path(job["out"]).exists()
        assert "--execute" not in job["command"]
        command = job["command"]
        parsed = build_parser().parse_args(command[4:])
        assert parsed.seed == job["seed"] and parsed.device == "cpu"
        # The training validator treats zero as no batches, not unlimited.
        assert int(command[command.index("--validation-batches") + 1]) == 36
        assert int(command[command.index("--validation-crops-per-frame") + 1]) == 2
        assert int(command[command.index("--validation-seed") + 1]) == 42
        assert int(command[command.index("--max-steps") + 1]) == 10800
        manifest=json.loads((out/f"manifest_n{job['training_frames']:03d}.json").read_text(encoding="utf-8"))
        assert manifest["splits"]["validation"] == meta["validation_ids"]
        assert len(manifest["splits"]["train"]) == job["training_frames"]


@pytest.mark.parametrize("case", ["missing", "dataset", "definition", "layout", "couplers"])
def test_plan_rejects_stale_or_detailed_inputs_before_writing(tmp_path, case):
    _, full = prepared_demo_manifest()
    if case == "missing":
        full.pop("source_fingerprints")
    elif case == "dataset":
        full["source_fingerprints"]["dataset_sha256"] = "0" * 64
    elif case in ("definition", "layout"):
        full["source_fingerprints"]["designs"]["demo"][case + "_sha256"] = "0" * 64
    else:
        next(iter(full["frames"].values()))["grating_couplers_px"] = [
            {"centroid": [10, 10], "pitch_norm": 0.5, "duty": 0.5}
        ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(full), encoding="utf-8")
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="fingerprints|grating annotations"):
        curve.prepare(path, out, [0], 10800, "cpu")
    assert not out.exists()
