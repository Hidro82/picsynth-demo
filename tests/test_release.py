"""Demo recipe batch schedule."""

from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_demo_recipe_has_one_optimizer_batch_per_source_frame_per_epoch():
    from picsynth.model.dataset import FrameGroupedBatchSampler

    config = yaml.safe_load((ROOT / "recipes/demo.yaml").read_text())["training"]
    sampler = FrameGroupedBatchSampler(
        360,
        config["patches_per_frame"],
        config["batch"],
        config["frames_per_batch"],
        seed=config["seed"],
    )
    batches = list(sampler)
    assert len(sampler) == len(batches) == 360
    assert all(len(batch) == 4 for batch in batches)
    assert sorted(i for batch in batches for i in batch) == list(range(1440))
